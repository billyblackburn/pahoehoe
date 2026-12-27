"""Cross-process zero-copy Vulkan GPU IPC using ``vkinterop`` + Unix ``SCM_RIGHTS``.

Demonstrates two separate Python processes (never ``fork()`` after Vulkan init)
sharing a single ``pahoe.Array`` backing buffer and synchronizing GPU compute
passes with ``SYNC_FD`` (preferred; works on RADV, NVIDIA, and Mesa Lavapipe)
or ``OPAQUE_FD`` timeline semaphores — with zero host copies in the worker process.

Usage:
    python examples/cross_process_ipc.py
"""

from __future__ import annotations

import argparse
import array
import json
import os
import socket
import subprocess
import sys

import numpy as np
import pahoe
from pahoe import dlpack

AFFINE_SHADER = """
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> buf;
struct P { uint n; uint mult; uint add; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(64, 1, 1)]
void affine(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.n) buf[tid.x] = buf[tid.x] * pc.mult + pc.add;
}
"""


def _send_msg(sock: socket.socket, meta: dict, fds: list[int]) -> None:
    payload = json.dumps(meta).encode("utf-8")
    ancdata = []
    if fds:
        ancdata.append((socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds)))
    sock.sendmsg([payload], ancdata)


def _recv_msg(sock: socket.socket, max_fds: int = 4) -> tuple[dict, list[int]]:
    flags = getattr(socket, "MSG_CMSG_CLOEXEC", 0)
    anc_size = socket.CMSG_SPACE(array.array("i").itemsize * max_fds)
    data, ancdata, _msg_flags, _addr = sock.recvmsg(65536, anc_size, flags)
    fds: list[int] = []
    for cmsg_level, cmsg_type, cmsg_data in ancdata:
        if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
            arr = array.array("i")
            nbytes = len(cmsg_data) - (len(cmsg_data) % arr.itemsize)
            arr.frombytes(cmsg_data[:nbytes])
            fds.extend(int(fd) for fd in arr)
    return json.loads(data.decode("utf-8")), fds


def _close_fds(fds: list[int]) -> None:
    for fd in fds:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _run_worker(sock_fd: int) -> int:
    sock = socket.socket(fileno=sock_fd)
    fds: list[int] = []
    try:
        meta, fds = _recv_msg(sock)
        if not fds:
            raise RuntimeError("worker received no buffer FD from parent")
        buf_fd = fds[0]
        sem_mode = str(meta["sem_mode"])
        has_sync_fd = bool(meta["has_sync_fd"])
        sem_fd = fds[1] if (has_sync_fd and len(fds) > 1) else -1

        with pahoe.Device(0) as dev:
            dev.reset_stats()
            shared = dlpack.import_external_buffer(
                buf_fd,
                tuple(meta["shape"]),
                np.dtype(meta["dtype"]),
                device=dev,
                handle_type=str(meta["handle_type"]),
            )
            kern = pahoe.compile_kernel(AFFINE_SHADER, device=dev)
            ret_fds: list[int] = []
            ret_has_fd = False

            if sem_mode == "sync_fd":
                with dlpack.import_semaphore(sem_fd, device=dev, handle_type="sync_fd") as in_sem:
                    with dlpack.export_semaphore(dev, handle_type="sync_fd") as out_sem:
                        kern(buf=shared, mult=3, add=5)
                        dev.flush_sync(wait_sem=in_sem, signal_sem=out_sem, wait=False)
                        out_fd = out_sem.export_sync_fd()
                        if out_fd >= 0:
                            ret_fds.append(out_fd)
                            ret_has_fd = True
                        stats = dev.stats()
                        try:
                            _send_msg(
                                sock,
                                {
                                    "has_sync_fd": ret_has_fd,
                                    "downloads": int(stats.downloads),
                                    "uploads": int(stats.uploads),
                                },
                                ret_fds,
                            )
                        finally:
                            _close_fds(ret_fds)
                            ret_fds = []
                return 0
            elif sem_mode == "opaque_fd_timeline":
                with dlpack.import_semaphore(sem_fd, device=dev, timeline=True, handle_type="opaque_fd") as sem:
                    kern(buf=shared, mult=3, add=5)
                    dev.flush_sync(wait_sem=sem, wait_value=1, signal_sem=sem, signal_value=2, wait=False)
                    stats = dev.stats()
                    _send_msg(
                        sock,
                        {
                            "has_sync_fd": False,
                            "downloads": int(stats.downloads),
                            "uploads": int(stats.uploads),
                        },
                        [],
                    )
                return 0
            else:
                kern(buf=shared, mult=3, add=5)
                dev.sync()

            stats = dev.stats()
            try:
                _send_msg(
                    sock,
                    {
                        "has_sync_fd": ret_has_fd,
                        "downloads": int(stats.downloads),
                        "uploads": int(stats.uploads),
                    },
                    ret_fds,
                )
            finally:
                _close_fds(ret_fds)
            return 0
    finally:
        _close_fds(fds)
        sock.close()


def _run_parent() -> int:
    n = 64
    init = np.arange(n, dtype=np.uint32)
    expected = (init * np.uint32(2) + np.uint32(1)) * np.uint32(3) + np.uint32(5) + np.uint32(100)

    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        with pahoe.Device(0) as dev:
            caps = dlpack.capabilities(dev)
            if not caps.vulkan_external_memory:
                print("[skip] Vulkan external memory buffer interop unavailable on this device")
                return 0

            if caps.semaphore_sync_fd:
                sem_mode = "sync_fd"
            elif caps.semaphore_opaque_fd and caps.timeline_semaphore:
                sem_mode = "opaque_fd_timeline"
            else:
                sem_mode = "none"

            print(
                f"[info] device={dev.name!r} "
                f"buf_handles={caps.supported_buffer_handles} "
                f"sem_handles={caps.supported_semaphore_handles} "
                f"selected_sem={sem_mode}"
            )

            proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--worker-fd", str(child_sock.fileno())],
                pass_fds=(child_sock.fileno(),),
            )
            child_sock.close()

            shared = dlpack.empty_shareable((n,), np.uint32, device=dev)
            shared.buffer.upload(init)
            kern = pahoe.compile_kernel(AFFINE_SHADER, device=dev)

            with dlpack.export_external_buffer(shared, copy=False) as ext_buf:
                send_fds = [ext_buf.fd]
                meta = {
                    "shape": list(shared.shape),
                    "dtype": str(shared.dtype),
                    "handle_type": ext_buf.handle_type,
                    "sem_mode": sem_mode,
                    "has_sync_fd": False,
                }
                if sem_mode == "sync_fd":
                    with dlpack.export_semaphore(dev, handle_type="sync_fd") as out_sem:
                        kern(buf=shared, mult=2, add=1)
                        dev.flush_sync(signal_sem=out_sem, wait=False)
                        sync_fd = out_sem.export_sync_fd()
                        if sync_fd >= 0:
                            send_fds.append(sync_fd)
                            meta["has_sync_fd"] = True
                        try:
                            _send_msg(parent_sock, meta, send_fds)
                        finally:
                            if sync_fd >= 0:
                                os.close(sync_fd)

                        reply, reply_fds = _recv_msg(parent_sock)
                        try:
                            ret_fd = reply_fds[0] if (reply.get("has_sync_fd") and reply_fds) else -1
                            with dlpack.import_semaphore(ret_fd, device=dev, handle_type="sync_fd") as ret_sem:
                                kern(buf=shared, mult=1, add=100)
                                dev.flush_sync(wait_sem=ret_sem)
                        finally:
                            _close_fds(reply_fds)

                elif sem_mode == "opaque_fd_timeline":
                    with dlpack.export_semaphore(dev, timeline=True, initial_value=0) as tl_sem:
                        kern(buf=shared, mult=2, add=1)
                        dev.flush_sync(signal_sem=tl_sem, signal_value=1, wait=False)
                        send_fds.append(tl_sem.fd)
                        meta["has_sync_fd"] = True
                        _send_msg(parent_sock, meta, send_fds)
                        reply, reply_fds = _recv_msg(parent_sock)
                        _close_fds(reply_fds)
                        kern(buf=shared, mult=1, add=100)
                        dev.flush_sync(wait_sem=tl_sem, wait_value=2)
                else:
                    kern(buf=shared, mult=2, add=1)
                    dev.sync()
                    _send_msg(parent_sock, meta, send_fds)
                    reply, reply_fds = _recv_msg(parent_sock)
                    _close_fds(reply_fds)
                    kern(buf=shared, mult=1, add=100)
                    dev.sync()

            rc = proc.wait(timeout=30)
            if rc != 0:
                raise RuntimeError(f"worker process exited with code {rc}")
            assert reply["uploads"] == 0, f"expected 0 worker uploads, got {reply['uploads']}"
            assert reply["downloads"] == 0, f"expected 0 worker downloads, got {reply['downloads']}"

            got = shared.to_numpy()
            np.testing.assert_array_equal(got, expected)
            print(
                f"[ok] cross-process zero-copy IPC verified ({n} uint32, "
                f"worker uploads=0 downloads=0, sem={sem_mode})"
            )
            return 0
    finally:
        parent_sock.close()
        try:
            child_sock.close()
        except OSError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-process zero-copy Vulkan GPU IPC example.")
    parser.add_argument("--worker-fd", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_fd is not None:
        return _run_worker(args.worker_fd)
    return _run_parent()


if __name__ == "__main__":
    raise SystemExit(main())
