"""Zero-copy ``pahoe.Array`` compute-to-EGL/OpenGL interop using ``vkinterop`` FDs + ``SYNC_FD``.

Stepping in for: CPU readbacks between Vulkan compute and an OpenGL/EGL
renderer. Standard DLPack cannot hand a GPU buffer or a Linux ``sync_file``
fence to EGL/OpenGL. This standalone script lazily loads ``libEGL.so.1`` and
``libGL.so.1`` via ``ctypes`` (zero vendor SDK deps in ``pahoehoe`` core) and:

1. Matches the headless surfaceless EGL/OpenGL 4.5 context to ``pahoe.Device(0)``
   via the 16-byte ``GL_DEVICE_UUID_EXT`` == ``caps.device_uuid``.
2. Shares a ``pahoe.Array`` SSBO zero-copy via ``OPAQUE_FD`` (note: desktop GL's
   ``GL_EXT_memory_object_fd`` defines only ``GL_HANDLE_TYPE_OPAQUE_FD_EXT``;
   ``DMA_BUF`` buffer export is also probed/verified when advertised, e.g. for
   compositor/GBM/VA-API/Level Zero consumers).
3. Synchronizes the compute-to-EGL handoff with a one-shot ``SYNC_FD`` fence
   exported by ``pahoe`` (imported via ``EGL_ANDROID_native_fence_sync`` when
   advertised by EGL, or waited via ``select.poll()`` otherwise) and runs a
   bidirectional OpenGL -> ``pahoe`` round-trip verified bit-for-bit.

Run:
    python examples/integrations/dlpack/egl_dmabuf_sync_fd_example.py
"""

from __future__ import annotations

import ctypes
import os
import select
import sys

import numpy as np
import pahoe
from pahoe import dlpack

# EGL constants
EGL_NO_DISPLAY = ctypes.c_void_p(0)
EGL_NO_CONTEXT = ctypes.c_void_p(0)
EGL_NO_SURFACE = ctypes.c_void_p(0)
EGL_NONE = 0x3038
EGL_SURFACE_TYPE = 0x3033
EGL_RENDERABLE_TYPE = 0x3040
EGL_OPENGL_BIT = 0x0008
EGL_OPENGL_API = 0x30A2
EGL_CONTEXT_MAJOR_VERSION = 0x3098
EGL_CONTEXT_MINOR_VERSION = 0x30FB
EGL_CONTEXT_OPENGL_PROFILE_MASK = 0x30FD
EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT = 0x00000001
EGL_PLATFORM_SURFACELESS_MESA = 0x31DD
EGL_EXTENSIONS = 0x3055
EGL_SYNC_NATIVE_FENCE_ANDROID = 0x3144
EGL_SYNC_NATIVE_FENCE_FD_ANDROID = 0x3145
EGL_NO_SYNC_KHR = ctypes.c_void_p(0)

# OpenGL constants
GL_NO_ERROR = 0
GL_RENDERER = 0x1F01
GL_NUM_EXTENSIONS = 0x821D
GL_NUM_DEVICE_UUIDS_EXT = 0x9596
GL_DEVICE_UUID_EXT = 0x9597
GL_HANDLE_TYPE_OPAQUE_FD_EXT = 0x9586
GL_DEDICATED_MEMORY_OBJECT_EXT = 0x9581
GL_SHADER_STORAGE_BUFFER = 0x90D2

AFFINE_SHADER = """
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> buf;
struct P { uint n; uint mult; uint add; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(64, 1, 1)]
void affine(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.n) buf[tid.x] = buf[tid.x] * pc.mult + pc.add;
}
"""


def _load_egl_gl():
    try:
        egl = ctypes.CDLL("libEGL.so.1")
        gl = ctypes.CDLL("libGL.so.1")
    except OSError:
        return None, None

    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    egl.eglGetProcAddress.restype = ctypes.c_void_p
    egl.eglGetDisplay.argtypes = [ctypes.c_void_p]
    egl.eglGetDisplay.restype = ctypes.c_void_p
    egl.eglInitialize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    egl.eglInitialize.restype = ctypes.c_uint
    egl.eglTerminate.argtypes = [ctypes.c_void_p]
    egl.eglTerminate.restype = ctypes.c_uint
    egl.eglBindAPI.argtypes = [ctypes.c_uint]
    egl.eglBindAPI.restype = ctypes.c_uint
    egl.eglQueryString.argtypes = [ctypes.c_void_p, ctypes.c_int]
    egl.eglQueryString.restype = ctypes.c_char_p
    egl.eglChooseConfig.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    egl.eglChooseConfig.restype = ctypes.c_uint
    egl.eglCreateContext.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    egl.eglCreateContext.restype = ctypes.c_void_p
    egl.eglDestroyContext.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    egl.eglDestroyContext.restype = ctypes.c_uint
    egl.eglMakeCurrent.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    egl.eglMakeCurrent.restype = ctypes.c_uint

    gl.glGetError.argtypes = []
    gl.glGetError.restype = ctypes.c_uint
    gl.glGetString.argtypes = [ctypes.c_uint]
    gl.glGetString.restype = ctypes.c_char_p
    gl.glGetIntegerv.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_int)]
    gl.glGetIntegerv.restype = None
    gl.glFinish.argtypes = []
    gl.glFinish.restype = None
    gl.glFlush.argtypes = []
    gl.glFlush.restype = None
    gl.glGenBuffers.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
    gl.glGenBuffers.restype = None
    gl.glDeleteBuffers.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
    gl.glDeleteBuffers.restype = None
    gl.glBindBuffer.argtypes = [ctypes.c_uint, ctypes.c_uint]
    gl.glBindBuffer.restype = None
    gl.glBufferSubData.argtypes = [ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_ssize_t, ctypes.c_void_p]
    gl.glBufferSubData.restype = None
    gl.glGetBufferSubData.argtypes = [ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_ssize_t, ctypes.c_void_p]
    gl.glGetBufferSubData.restype = None
    return egl, gl


def _proc(egl, name: bytes, restype, *argtypes):
    addr = egl.eglGetProcAddress(name)
    if not addr:
        return None
    return ctypes.CFUNCTYPE(restype, *argtypes)(addr)


def main() -> int:
    egl, gl = _load_egl_gl()
    if egl is None or gl is None:
        print("[skip] libEGL.so.1 / libGL.so.1 not available")
        return 0

    get_platform_display = _proc(
        egl,
        b"eglGetPlatformDisplayEXT",
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    )
    dpy = (
        get_platform_display(EGL_PLATFORM_SURFACELESS_MESA, None, None)
        if get_platform_display is not None
        else egl.eglGetDisplay(None)
    )
    if not dpy:
        dpy = egl.eglGetDisplay(None)
    if not dpy:
        print("[skip] no EGL display available")
        return 0

    maj, min_ = ctypes.c_int(0), ctypes.c_int(0)
    if not egl.eglInitialize(dpy, ctypes.byref(maj), ctypes.byref(min_)):
        print("[skip] eglInitialize failed")
        return 0

    ctx = None
    gl_mem = ctypes.c_uint(0)
    gl_buf = ctypes.c_uint(0)
    gl_sem_sig = ctypes.c_uint(0)
    gl_delete_mem = None
    gl_delete_sem = None
    buf_fd = -1
    sem_g2v_fd = -1

    try:
        egl_exts_raw = egl.eglQueryString(dpy, EGL_EXTENSIONS) or b""
        egl_exts = set(egl_exts_raw.decode("ascii", errors="replace").split())
        if not egl.eglBindAPI(EGL_OPENGL_API):
            print("[skip] eglBindAPI(EGL_OPENGL_API) unsupported")
            return 0

        cfg_attrs = (ctypes.c_int * 5)(
            EGL_SURFACE_TYPE,
            0,
            EGL_RENDERABLE_TYPE,
            EGL_OPENGL_BIT,
            EGL_NONE,
        )
        cfg = ctypes.c_void_p()
        num_cfg = ctypes.c_int(0)
        if not egl.eglChooseConfig(dpy, cfg_attrs, ctypes.byref(cfg), 1, ctypes.byref(num_cfg)) or num_cfg.value < 1:
            print("[skip] no surfaceless OpenGL EGLConfig available")
            return 0

        ctx_attrs = (ctypes.c_int * 7)(
            EGL_CONTEXT_MAJOR_VERSION,
            4,
            EGL_CONTEXT_MINOR_VERSION,
            5,
            EGL_CONTEXT_OPENGL_PROFILE_MASK,
            EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
            EGL_NONE,
        )
        ctx = egl.eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attrs)
        if not ctx or not egl.eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx):
            print("[skip] OpenGL 4.5 core surfaceless context unavailable")
            return 0

        renderer = (gl.glGetString(GL_RENDERER) or b"?").decode("utf-8", errors="replace")
        gl_get_stringi = _proc(egl, b"glGetStringi", ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint)
        gl_get_ubyi = _proc(
            egl, b"glGetUnsignedBytei_vEXT", None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_ubyte)
        )
        gl_create_mem = _proc(
            egl, b"glCreateMemoryObjectsEXT", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)
        )
        gl_delete_mem = _proc(
            egl, b"glDeleteMemoryObjectsEXT", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)
        )
        gl_mem_param_iv = _proc(
            egl,
            b"glMemoryObjectParameterivEXT",
            None,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_int),
        )
        gl_import_mem_fd = _proc(
            egl, b"glImportMemoryFdEXT", None, ctypes.c_uint, ctypes.c_ulonglong, ctypes.c_uint, ctypes.c_int
        )
        gl_buf_storage_mem = _proc(
            egl, b"glBufferStorageMemEXT", None, ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_uint, ctypes.c_ulonglong
        )
        gl_gen_sem = _proc(egl, b"glGenSemaphoresEXT", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        gl_delete_sem = _proc(
            egl, b"glDeleteSemaphoresEXT", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)
        )
        gl_import_sem_fd = _proc(
            egl, b"glImportSemaphoreFdEXT", None, ctypes.c_uint, ctypes.c_uint, ctypes.c_int
        )
        gl_signal_sem = _proc(
            egl,
            b"glSignalSemaphoreEXT",
            None,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_uint),
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_uint),
        )

        num_exts = ctypes.c_int(0)
        gl.glGetIntegerv(GL_NUM_EXTENSIONS, ctypes.byref(num_exts))
        gl_exts = {
            (gl_get_stringi(0x1F03, i) or b"").decode("ascii", errors="replace")
            for i in range(num_exts.value)
        } if gl_get_stringi is not None else set()

        required_gl = {
            "GL_EXT_memory_object",
            "GL_EXT_memory_object_fd",
            "GL_EXT_semaphore",
            "GL_EXT_semaphore_fd",
        }
        if not required_gl.issubset(gl_exts) or None in (
            gl_get_ubyi,
            gl_create_mem,
            gl_delete_mem,
            gl_mem_param_iv,
            gl_import_mem_fd,
            gl_buf_storage_mem,
            gl_gen_sem,
            gl_delete_sem,
            gl_import_sem_fd,
            gl_signal_sem,
        ):
            print(f"[skip] OpenGL renderer {renderer!r} lacks required EXT_memory_object_fd / EXT_semaphore_fd")
            return 0

        num_uuids = ctypes.c_int(0)
        gl.glGetIntegerv(GL_NUM_DEVICE_UUIDS_EXT, ctypes.byref(num_uuids))
        gl_uuids = []
        for i in range(max(0, num_uuids.value)):
            u = (ctypes.c_ubyte * 16)()
            gl_get_ubyi(GL_DEVICE_UUID_EXT, i, u)
            gl_uuids.append(bytes(u))

        egl_create_sync = _proc(
            egl, b"eglCreateSyncKHR", ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)
        )
        egl_wait_sync = _proc(egl, b"eglWaitSyncKHR", ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
        egl_destroy_sync = _proc(egl, b"eglDestroySyncKHR", ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p)
        has_native_fence = (
            "EGL_ANDROID_native_fence_sync" in egl_exts
            and egl_create_sync is not None
            and egl_wait_sync is not None
            and egl_destroy_sync is not None
        )

        with pahoe.Device(0) as dev:
            caps = dlpack.capabilities(dev)
            if not (caps.opaque_fd_buffer and caps.device_uuid in gl_uuids):
                print(
                    f"[skip] Vulkan {dev.name!r} does not match OpenGL {renderer!r} UUID "
                    f"or lacks OPAQUE_FD buffer support"
                )
                return 0
            print(
                f"[info] matched Vulkan {dev.name!r} <-> OpenGL {renderer!r} by 16-byte deviceUUID "
                f"(dma_buf={caps.dma_buf_buffer}, sync_fd={caps.semaphore_sync_fd}, "
                f"egl_native_fence={has_native_fence})"
            )

            n = 16384
            init = np.arange(n, dtype=np.uint32)
            pass1_expected = init * np.uint32(2) + np.uint32(1)
            gl_write = (np.arange(n, dtype=np.uint32) * np.uint32(40503)) ^ np.uint32(0x5A3C96E1)
            pass2_expected = gl_write + np.uint32(100)

            # Also confirm DMA_BUF export works cleanly when advertised (for Wayland/GBM/VA-API/L0).
            if caps.dma_buf_buffer:
                dmabuf_arr = dlpack.empty_shareable((n,), np.uint32, device=dev, handle_type="dma_buf")
                with dlpack.export_external_buffer(dmabuf_arr, handle_type="dma_buf", copy=False) as ext_dmabuf:
                    assert ext_dmabuf.fd >= 0 and ext_dmabuf.handle_type == "dma_buf"
                    print(
                        f"[ok] verified DMA_BUF export fd={ext_dmabuf.fd} "
                        f"(alloc={ext_dmabuf.allocation_size} bytes, for compositor/GBM/VA-API consumers)"
                    )

            shared = dlpack.empty_shareable((n,), np.uint32, device=dev, handle_type="opaque_fd")
            shared.buffer.upload(init)
            kern = pahoe.compile_kernel(AFFINE_SHADER, device=dev)

            ext_buf = dlpack.export_external_buffer(shared, handle_type="opaque_fd", copy=False)
            try:
                buf_fd = os.dup(ext_buf.fd)
                while gl.glGetError() != GL_NO_ERROR:
                    pass
                gl_create_mem(1, ctypes.byref(gl_mem))
                ded = ctypes.c_int(1 if ext_buf.dedicated_allocation else 0)
                gl_mem_param_iv(gl_mem, GL_DEDICATED_MEMORY_OBJECT_EXT, ctypes.byref(ded))
                gl_import_mem_fd(gl_mem, ext_buf.allocation_size, GL_HANDLE_TYPE_OPAQUE_FD_EXT, buf_fd)
                err = gl.glGetError()
                if err != GL_NO_ERROR:
                    raise RuntimeError(f"glImportMemoryFdEXT failed: GL error 0x{err:x}")
                buf_fd = -1  # OpenGL owns the fd now.

                gl.glGenBuffers(1, ctypes.byref(gl_buf))
                gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER, gl_buf)
                gl_buf_storage_mem(GL_SHADER_STORAGE_BUFFER, ext_buf.size, gl_mem, 0)
                err = gl.glGetError()
                if err != GL_NO_ERROR:
                    raise RuntimeError(f"glBufferStorageMemEXT failed: GL error 0x{err:x}")
            finally:
                ext_buf.close()

            # Pass 1 (pahoe -> EGL/GL) synchronized with SYNC_FD when available.
            sync_mode = "sync_fd" if caps.semaphore_sync_fd else "fence"
            if caps.semaphore_sync_fd:
                with dlpack.export_semaphore(dev, handle_type="sync_fd") as sync_sem:
                    kern(buf=shared, mult=2, add=1)
                    dev.flush_sync(signal_sem=sync_sem, wait=False)
                    sync_fd = sync_sem.export_sync_fd()
                    if has_native_fence and sync_fd >= 0:
                        sync_attrs = (ctypes.c_int * 3)(
                            EGL_SYNC_NATIVE_FENCE_FD_ANDROID,
                            sync_fd,
                            EGL_NONE,
                        )
                        egl_sync = egl_create_sync(dpy, EGL_SYNC_NATIVE_FENCE_ANDROID, sync_attrs)
                        if not egl_sync:
                            os.close(sync_fd)
                            raise RuntimeError("eglCreateSyncKHR(EGL_SYNC_NATIVE_FENCE_ANDROID) failed")
                        try:
                            # eglCreateSyncKHR took ownership of sync_fd on success.
                            egl_wait_sync(dpy, egl_sync, 0)
                            sync_mode = "sync_fd+egl_native_fence"
                        finally:
                            egl_destroy_sync(dpy, egl_sync)
                    elif sync_fd >= 0:
                        try:
                            poller = select.poll()
                            poller.register(sync_fd, select.POLLIN)
                            events = poller.poll(5000)
                            assert events and (events[0][1] & select.POLLIN)
                            sync_mode = "sync_fd+poll"
                        finally:
                            os.close(sync_fd)
            else:
                kern(buf=shared, mult=2, add=1)
                dev.sync()

            gl_readback = np.empty_like(init)
            gl.glGetBufferSubData(
                GL_SHADER_STORAGE_BUFFER,
                0,
                gl_readback.nbytes,
                gl_readback.ctypes.data_as(ctypes.c_void_p),
            )
            gl.glFinish()
            np.testing.assert_array_equal(gl_readback, pass1_expected)
            print(f"[ok] Pass 1 (pahoe -> OpenGL/EGL): {n} uint32 verified bit-for-bit ({sync_mode})")

            # Pass 2 (OpenGL/EGL -> pahoe) via binary OPAQUE_FD semaphore when supported.
            if caps.semaphore_opaque_fd:
                sem_g2v = dlpack.export_semaphore(dev, timeline=False, handle_type="opaque_fd")
                try:
                    sem_g2v_fd = os.dup(sem_g2v.fd)
                    gl_gen_sem(1, ctypes.byref(gl_sem_sig))
                    gl_import_sem_fd(gl_sem_sig, GL_HANDLE_TYPE_OPAQUE_FD_EXT, sem_g2v_fd)
                    err = gl.glGetError()
                    if err != GL_NO_ERROR:
                        raise RuntimeError(f"glImportSemaphoreFdEXT failed: GL error 0x{err:x}")
                    sem_g2v_fd = -1  # OpenGL owns the fd now.

                    gl.glBufferSubData(
                        GL_SHADER_STORAGE_BUFFER,
                        0,
                        gl_write.nbytes,
                        gl_write.ctypes.data_as(ctypes.c_void_p),
                    )
                    gl_signal_sem(gl_sem_sig, 1, ctypes.byref(gl_buf), 0, None, None)
                    gl.glFlush()

                    kern(buf=shared, mult=1, add=100)
                    dev.flush_sync(wait_sem=sem_g2v)
                    gl.glFinish()
                finally:
                    sem_g2v.close()
            else:
                gl.glBufferSubData(
                    GL_SHADER_STORAGE_BUFFER,
                    0,
                    gl_write.nbytes,
                    gl_write.ctypes.data_as(ctypes.c_void_p),
                )
                gl.glFinish()
                kern(buf=shared, mult=1, add=100)
                dev.sync()

            np.testing.assert_array_equal(shared.to_numpy(), pass2_expected)
            print(f"[ok] Pass 2 (OpenGL/EGL -> pahoe): {n} uint32 verified bit-for-bit")
    finally:
        if buf_fd >= 0:
            os.close(buf_fd)
        if sem_g2v_fd >= 0:
            os.close(sem_g2v_fd)
        if ctx:
            if gl_buf.value:
                gl.glDeleteBuffers(1, ctypes.byref(gl_buf))
            if gl_mem.value and gl_delete_mem is not None:
                gl_delete_mem(1, ctypes.byref(gl_mem))
            if gl_sem_sig.value and gl_delete_sem is not None:
                gl_delete_sem(1, ctypes.byref(gl_sem_sig))
            gl.glFinish()
            egl.eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT)
            egl.eglDestroyContext(dpy, ctx)
        egl.eglTerminate(dpy)

    print("egl_dmabuf_sync_fd_example.py OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
