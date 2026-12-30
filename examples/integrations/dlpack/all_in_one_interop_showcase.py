"""All-in-One Zero-Copy Interop Showcase: Array -> IPC -> kDLVulkan -> NV12 DMA_BUF -> EGL.

Stepping in for: host readbacks (``.to_numpy()``) between compute, worker processes,
Vulkan contexts, video/media surfaces, and OpenGL/EGL rendering. Chains all five
Steam Deck-verified zero-copy boundaries in one continuous GPU pipeline with strict
``uploads == 0`` and ``downloads == 0`` assertions across every context and worker:

1. **``pahoe.Array`` compute (``dev1``):** radial wave-interference + concentric rings field
   built with NumPy NEP-13/18 ufuncs, copied into a shareable ``OPAQUE_FD`` buffer via Slang.
2. **Cross-process IPC (``AF_UNIX`` ``SOCK_SEQPACKET`` + ``SCM_RIGHTS`` + ``SYNC_FD``):**
   spawns a fresh Python worker process (never ``fork()`` after Vulkan init), passes two
   ``OPAQUE_FD`` buffers + sync fence, runs a Slang **lava/ember colormap + finite-difference
   edge highlight** kernel, and asserts worker ``uploads == 0, downloads == 0``.
3. **Same-process ``kDLVulkan`` DLPack v1.0:** exports ``rgba_ipc_shared.__dlpack__`` with
   ``dl_device=(kDLVulkan, dev1.index)`` and imports zero-copy onto ``dev2``.
4. **``pahoe.Image`` multi-plane ``NV12`` + ``DMA_BUF`` (M0–M2):** copies the RGBA8 buffer
   into a ``pahoe.Image``, GPU-converts BT.709 ``RGBA8 -> NV12``, exports the multi-plane
   ``DMA_BUF`` + DRM format modifier handle (``OPAQUE_FD`` fallback on software drivers),
   imports onto ``dev1``, GPU-converts BT.709 ``NV12 -> RGBA8``, and copies directly into
   the EGL-shared PBO buffer.
5. **Vulkan -> EGL/OpenGL 4.5 render (when EGL + UUID match):** imports a ``SYNC_FD`` fence
   via ``EGL_ANDROID_native_fence_sync``, unpacks the shared ``OPAQUE_FD`` PBO into an
   ``RGBA8`` texture GPU->GPU, and renders a fullscreen triangle into an offscreen FBO.

Uses only ``numpy`` and the Python standard library (including a pure-stdlib ``zlib`` PNG
writer for ``--save``).

Run:
    python examples/integrations/dlpack/all_in_one_interop_showcase.py
    python examples/integrations/dlpack/all_in_one_interop_showcase.py --save out.png
"""

from __future__ import annotations

import argparse
import array
import ctypes
import json
import os
import select
import socket
import struct
import subprocess
import sys
import zlib

import numpy as np
import pahoe
from pahoe import dlpack

# EGL / OpenGL constants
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

GL_NO_ERROR = 0
GL_RENDERER = 0x1F01
GL_NUM_DEVICE_UUIDS_EXT = 0x9596
GL_DEVICE_UUID_EXT = 0x9597
GL_HANDLE_TYPE_OPAQUE_FD_EXT = 0x9586
GL_DEDICATED_MEMORY_OBJECT_EXT = 0x9581
GL_PIXEL_UNPACK_BUFFER = 0x88EC
GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_NEAREST = 0x2600
GL_CLAMP_TO_EDGE = 0x812F
GL_RGBA = 0x1908
GL_RGBA8 = 0x8058
GL_UNSIGNED_BYTE = 0x1401
GL_FRAMEBUFFER = 0x8D40
GL_COLOR_ATTACHMENT0 = 0x8CE0
GL_FRAMEBUFFER_COMPLETE = 0x8CD5
GL_COLOR_BUFFER_BIT = 0x00004000
GL_TRIANGLES = 0x0004
GL_VERTEX_SHADER = 0x8B31
GL_FRAGMENT_SHADER = 0x8B30
GL_COMPILE_STATUS = 0x8B81
GL_LINK_STATUS = 0x8B82
GL_TEXTURE0 = 0x84C0

COPY_F32_SHADER = """
[[vk::binding(0, 0)]] StructuredBuffer<float> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> dst;
struct P { uint n; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(64, 1, 1)]
void copy_f32(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.n) dst[tid.x] = src[tid.x];
}
"""

COLORMAP_EDGE_SHADER = """
[[vk::binding(0, 0)]] StructuredBuffer<float> field;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> rgba;
struct P { uint w; uint h; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(8, 8, 1)]
void colormap_edge(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.w || tid.y >= pc.h) return;
    uint w = pc.w;
    uint h = pc.h;
    uint x = tid.x;
    uint y = tid.y;
    uint idx = y * w + x;
    float v = clamp(field[idx], 0.0f, 1.0f);

    uint xm = (x > 0u) ? (x - 1u) : 0u;
    uint xp = (x + 1u < w) ? (x + 1u) : (w - 1u);
    uint ym = (y > 0u) ? (y - 1u) : 0u;
    uint yp = (y + 1u < h) ? (y + 1u) : (h - 1u);
    float gx = field[y * w + xp] - field[y * w + xm];
    float gy = field[yp * w + x] - field[ym * w + x];
    float edge = clamp(sqrt(gx * gx + gy * gy) * 3.5f, 0.0f, 1.0f);

    // Pahoehoe lava / obsidian-to-ember palette with bright gradient ridges.
    float r = clamp(v * 1.45f + edge * 0.45f, 0.0f, 1.0f);
    float g = clamp(pow(v, 1.8f) * 1.05f + edge * 0.35f, 0.0f, 1.0f);
    float b = clamp(0.14f + 0.32f * (1.0f - v) + pow(v, 3.0f) * 0.55f + edge * 0.25f, 0.0f, 1.0f);

    uint ur = uint(floor(r * 255.0f + 0.5f));
    uint ug = uint(floor(g * 255.0f + 0.5f));
    uint ub = uint(floor(b * 255.0f + 0.5f));
    rgba[idx] = ur | (ug << 8u) | (ub << 16u) | (0xFFu << 24u);
}
"""

VS_SRC = b"""#version 450 core
out vec2 v_uv;
void main() {
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    v_uv = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.0, 1.0);
}
"""

FS_SRC = b"""#version 450 core
uniform sampler2D u_tex;
in vec2 v_uv;
out vec4 frag_color;
void main() {
    frag_color = texture(u_tex, v_uv);
}
"""


def _write_png_rgb(path: str, rgba: np.ndarray) -> None:
    """Write an RGBA8 image as an RGB PNG using only Python's standard library."""
    h, w, _ = rgba.shape
    rgb = np.ascontiguousarray(rgba[..., :3], dtype=np.uint8)
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def _send_msg(sock: socket.socket, meta: dict, fds: list[int]) -> None:
    payload = json.dumps(meta).encode("utf-8")
    ancdata = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))] if fds else []
    sock.sendmsg([payload], ancdata)


def _recv_msg(sock: socket.socket, max_fds: int = 8) -> tuple[dict, list[int]]:
    flags = getattr(socket, "MSG_CMSG_CLOEXEC", 0)
    anc_size = socket.CMSG_SPACE(array.array("i").itemsize * max_fds)
    data, ancdata, _msg_flags, _addr = sock.recvmsg(65536, anc_size, flags)
    fds: list[int] = []
    for level, typ, cdata in ancdata:
        if level == socket.SOL_SOCKET and typ == socket.SCM_RIGHTS:
            arr = array.array("i")
            nbytes = len(cdata) - (len(cdata) % arr.itemsize)
            arr.frombytes(cdata[:nbytes])
            fds.extend(int(fd) for fd in arr)
    return json.loads(data.decode("utf-8")), fds


def _close_fds(fds: list[int]) -> None:
    for fd in fds:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _cpu_field_and_colormap(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (x - w * 0.5) / (w * 0.5)
    ny = (y - h * 0.5) / (h * 0.5)
    r = np.sqrt(nx * nx + ny * ny)
    rings = 0.5 + 0.5 * np.sin(r * 16.0 - 0.5)
    swirl = 0.5 + 0.5 * np.cos(nx * 6.0 + np.sin(ny * 5.0))
    glow = np.exp(-r * r * 1.4)
    field = np.clip(0.50 * rings + 0.30 * swirl + 0.20 * glow, 0.0, 1.0).astype(np.float32)

    xm = np.clip(np.arange(w) - 1, 0, w - 1)
    xp = np.clip(np.arange(w) + 1, 0, w - 1)
    ym = np.clip(np.arange(h) - 1, 0, h - 1)
    yp = np.clip(np.arange(h) + 1, 0, h - 1)
    gx = field[:, xp] - field[:, xm]
    gy = field[yp, :] - field[ym, :]
    edge = np.clip(np.sqrt(gx * gx + gy * gy) * 3.5, 0.0, 1.0)

    rr = np.clip(field * 1.45 + edge * 0.45, 0.0, 1.0)
    gg = np.clip(np.power(field, 1.8) * 1.05 + edge * 0.35, 0.0, 1.0)
    bb = np.clip(0.14 + 0.32 * (1.0 - field) + np.power(field, 3.0) * 0.55 + edge * 0.25, 0.0, 1.0)
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = np.floor(rr * 255.0 + 0.5).astype(np.uint8)
    rgba[..., 1] = np.floor(gg * 255.0 + 0.5).astype(np.uint8)
    rgba[..., 2] = np.floor(bb * 255.0 + 0.5).astype(np.uint8)
    rgba[..., 3] = 255
    return field, rgba


def _run_worker(sock_fd: int) -> int:
    sock = socket.socket(fileno=sock_fd)
    fds: list[int] = []
    try:
        meta, fds = _recv_msg(sock)
        if len(fds) < 2:
            raise RuntimeError(f"worker expected at least 2 buffer FDs, got {len(fds)}")
        field_fd, rgba_fd = fds[0], fds[1]
        sem_mode = str(meta["sem_mode"])
        has_sem_fd = bool(meta["has_sem_fd"])
        sem_fd = fds[2] if (has_sem_fd and len(fds) > 2) else -1
        w, h = int(meta["w"]), int(meta["h"])
        htype = str(meta["handle_type"])

        with pahoe.Device(0) as dev:
            field_buf = dlpack.import_external_buffer(field_fd, (h, w), np.float32, device=dev, handle_type=htype)
            rgba_buf = dlpack.import_external_buffer(rgba_fd, (h, w), np.uint32, device=dev, handle_type=htype)
            kern = pahoe.compile_kernel(COLORMAP_EDGE_SHADER, entry="colormap_edge", device=dev)
            dev.reset_stats()
            grid = ((w + 7) // 8, (h + 7) // 8, 1)
            ret_fds: list[int] = []
            ret_has_fd = False

            if sem_mode == "sync_fd":
                with dlpack.import_semaphore(sem_fd, device=dev, handle_type="sync_fd") as in_sem:
                    with dlpack.export_semaphore(dev, handle_type="sync_fd") as out_sem:
                        kern(field=field_buf, rgba=rgba_buf, w=w, h=h, grid=grid)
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
                                    "uploads": int(stats.uploads),
                                    "downloads": int(stats.downloads),
                                    "dispatches": int(stats.dispatches),
                                },
                                ret_fds,
                            )
                        finally:
                            _close_fds(ret_fds)
                return 0

            with dlpack.import_semaphore(sem_fd, device=dev, timeline=True, handle_type="opaque_fd") as sem:
                kern(field=field_buf, rgba=rgba_buf, w=w, h=h, grid=grid)
                dev.flush_sync(wait_sem=sem, wait_value=1, signal_sem=sem, signal_value=2, wait=False)
                stats = dev.stats()
                _send_msg(
                    sock,
                    {
                        "has_sync_fd": False,
                        "uploads": int(stats.uploads),
                        "downloads": int(stats.downloads),
                        "dispatches": int(stats.dispatches),
                    },
                    [],
                )
        return 0
    finally:
        _close_fds(fds)
        sock.close()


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
    egl.eglCreateContext.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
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
    gl.glGenTextures.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
    gl.glGenTextures.restype = None
    gl.glDeleteTextures.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
    gl.glDeleteTextures.restype = None
    gl.glBindTexture.argtypes = [ctypes.c_uint, ctypes.c_uint]
    gl.glBindTexture.restype = None
    gl.glTexParameteri.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_int]
    gl.glTexParameteri.restype = None
    gl.glTexImage2D.argtypes = [
        ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
    ]
    gl.glTexImage2D.restype = None
    gl.glTexSubImage2D.argtypes = [
        ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
    ]
    gl.glTexSubImage2D.restype = None
    gl.glViewport.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    gl.glViewport.restype = None
    gl.glClear.argtypes = [ctypes.c_uint]
    gl.glClear.restype = None
    gl.glDrawArrays.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_int]
    gl.glDrawArrays.restype = None
    gl.glReadPixels.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
    ]
    gl.glReadPixels.restype = None
    return egl, gl


def _proc(egl, name: bytes, restype, *argtypes):
    addr = egl.eglGetProcAddress(name)
    return ctypes.CFUNCTYPE(restype, *argtypes)(addr) if addr else None


class _EglSession:
    """Minimal headless EGL/OpenGL 4.5 context for zero-copy PBO texture rendering."""

    def __init__(self, w: int, h: int, vk_uuid: bytes) -> None:
        self.ok = False
        self.renderer = ""
        self.has_native_fence = False
        self.w = w
        self.h = h
        self._egl, self._gl = _load_egl_gl()
        self._dpy = EGL_NO_DISPLAY
        self._ctx = EGL_NO_CONTEXT
        self._gl_mem = ctypes.c_uint(0)
        self._gl_pbo = ctypes.c_uint(0)
        self._gl_src_tex = ctypes.c_uint(0)
        self._gl_fbo_tex = ctypes.c_uint(0)
        self._gl_fbo = ctypes.c_uint(0)
        self._gl_vao = ctypes.c_uint(0)
        self._gl_prog = 0

        if self._egl is None:
            return
        egl, gl = self._egl, self._gl
        get_platform_dpy = _proc(
            egl, b"eglGetPlatformDisplayEXT", ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)
        )
        dpy = get_platform_dpy(EGL_PLATFORM_SURFACELESS_MESA, None, None) if get_platform_dpy else egl.eglGetDisplay(None)
        if not dpy or not egl.eglInitialize(dpy, None, None):
            return
        self._dpy = dpy
        if not egl.eglBindAPI(EGL_OPENGL_API):
            return
        cfg_attrs = (ctypes.c_int * 5)(EGL_SURFACE_TYPE, 0, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE)
        cfg = ctypes.c_void_p(0)
        n_cfg = ctypes.c_int(0)
        if not egl.eglChooseConfig(dpy, cfg_attrs, ctypes.byref(cfg), 1, ctypes.byref(n_cfg)) or n_cfg.value < 1:
            return
        ctx_attrs = (ctypes.c_int * 7)(
            EGL_CONTEXT_MAJOR_VERSION, 4,
            EGL_CONTEXT_MINOR_VERSION, 5,
            EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
            EGL_NONE,
        )
        ctx = egl.eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attrs)
        if not ctx or not egl.eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx):
            return
        self._ctx = ctx

        r_raw = gl.glGetString(GL_RENDERER)
        self.renderer = r_raw.decode("utf-8", "replace") if r_raw else "unknown"
        egl_exts = (egl.eglQueryString(dpy, EGL_EXTENSIONS) or b"").decode("ascii", "replace")

        self._gl_get_ubyi = _proc(egl, b"glGetUnsignedBytei_vEXT", None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_ubyte))
        self._gl_create_mem = _proc(egl, b"glCreateMemoryObjectsEXT", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        self._gl_delete_mem = _proc(egl, b"glDeleteMemoryObjectsEXT", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        self._gl_mem_param_iv = _proc(egl, b"glMemoryObjectParameterivEXT", None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int))
        self._gl_import_mem_fd = _proc(egl, b"glImportMemoryFdEXT", None, ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint, ctypes.c_int)
        self._gl_buf_storage_mem = _proc(egl, b"glBufferStorageMemEXT", None, ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_uint, ctypes.c_uint64)
        self._gl_gen_fbo = _proc(egl, b"glGenFramebuffers", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        self._gl_delete_fbo = _proc(egl, b"glDeleteFramebuffers", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        self._gl_bind_fbo = _proc(egl, b"glBindFramebuffer", None, ctypes.c_uint, ctypes.c_uint)
        self._gl_fbo_tex2d = _proc(egl, b"glFramebufferTexture2D", None, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_int)
        self._gl_check_fbo = _proc(egl, b"glCheckFramebufferStatus", ctypes.c_uint, ctypes.c_uint)
        self._gl_gen_vao = _proc(egl, b"glGenVertexArrays", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        self._gl_delete_vao = _proc(egl, b"glDeleteVertexArrays", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        self._gl_bind_vao = _proc(egl, b"glBindVertexArray", None, ctypes.c_uint)
        self._gl_use_prog = _proc(egl, b"glUseProgram", None, ctypes.c_uint)
        self._gl_delete_prog = _proc(egl, b"glDeleteProgram", None, ctypes.c_uint)
        self._gl_get_uniform = _proc(egl, b"glGetUniformLocation", ctypes.c_int, ctypes.c_uint, ctypes.c_char_p)
        self._gl_uniform1i = _proc(egl, b"glUniform1i", None, ctypes.c_int, ctypes.c_int)
        self._gl_active_tex = _proc(egl, b"glActiveTexture", None, ctypes.c_uint)

        if not all((
            self._gl_get_ubyi, self._gl_create_mem, self._gl_delete_mem,
            self._gl_mem_param_iv, self._gl_import_mem_fd, self._gl_buf_storage_mem,
            self._gl_gen_fbo, self._gl_delete_fbo, self._gl_bind_fbo, self._gl_fbo_tex2d,
            self._gl_check_fbo, self._gl_gen_vao, self._gl_delete_vao, self._gl_bind_vao,
            self._gl_use_prog, self._gl_delete_prog, self._gl_get_uniform, self._gl_uniform1i,
            self._gl_active_tex,
        )):
            return

        num_uuids = ctypes.c_int(0)
        gl.glGetIntegerv(GL_NUM_DEVICE_UUIDS_EXT, ctypes.byref(num_uuids))
        gl_uuids = []
        for i in range(max(0, num_uuids.value)):
            u = (ctypes.c_ubyte * 16)()
            self._gl_get_ubyi(GL_DEVICE_UUID_EXT, i, u)
            gl_uuids.append(bytes(u))
        if vk_uuid not in gl_uuids:
            return

        self._egl_create_sync = _proc(egl, b"eglCreateSyncKHR", ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_int))
        self._egl_wait_sync = _proc(egl, b"eglWaitSyncKHR", ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
        self._egl_destroy_sync = _proc(egl, b"eglDestroySyncKHR", ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p)
        self.has_native_fence = (
            "EGL_ANDROID_native_fence_sync" in egl_exts
            and self._egl_create_sync is not None
            and self._egl_wait_sync is not None
            and self._egl_destroy_sync is not None
        )

        # Build shader program, VAO, textures, and offscreen FBO.
        gl_create_shader = _proc(egl, b"glCreateShader", ctypes.c_uint, ctypes.c_uint)
        gl_shader_source = _proc(egl, b"glShaderSource", None, ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_int))
        gl_compile_shader = _proc(egl, b"glCompileShader", None, ctypes.c_uint)
        gl_get_shader_iv = _proc(egl, b"glGetShaderiv", None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int))
        gl_delete_shader = _proc(egl, b"glDeleteShader", None, ctypes.c_uint)
        gl_create_program = _proc(egl, b"glCreateProgram", ctypes.c_uint)
        gl_attach_shader = _proc(egl, b"glAttachShader", None, ctypes.c_uint, ctypes.c_uint)
        gl_link_program = _proc(egl, b"glLinkProgram", None, ctypes.c_uint)
        gl_get_program_iv = _proc(egl, b"glGetProgramiv", None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int))

        def _compile(stage: int, src: bytes) -> int:
            sh = gl_create_shader(stage)
            gl_shader_source(sh, 1, (ctypes.c_char_p * 1)(src), None)
            gl_compile_shader(sh)
            ok = ctypes.c_int(0)
            gl_get_shader_iv(sh, GL_COMPILE_STATUS, ctypes.byref(ok))
            if not ok.value:
                raise RuntimeError("OpenGL shader compilation failed")
            return sh

        vs = _compile(GL_VERTEX_SHADER, VS_SRC)
        fs = _compile(GL_FRAGMENT_SHADER, FS_SRC)
        prog = gl_create_program()
        gl_attach_shader(prog, vs)
        gl_attach_shader(prog, fs)
        gl_link_program(prog)
        gl_delete_shader(vs)
        gl_delete_shader(fs)
        linked = ctypes.c_int(0)
        gl_get_program_iv(prog, GL_LINK_STATUS, ctypes.byref(linked))
        if not linked.value:
            raise RuntimeError("OpenGL program link failed")
        self._gl_prog = prog
        self._gl_use_prog(prog)
        self._gl_uniform1i(self._gl_get_uniform(prog, b"u_tex"), 0)

        self._gl_gen_vao(1, ctypes.byref(self._gl_vao))
        self._gl_bind_vao(self._gl_vao)
        for tex in (self._gl_src_tex, self._gl_fbo_tex):
            gl.glGenTextures(1, ctypes.byref(tex))
            gl.glBindTexture(GL_TEXTURE_2D, tex)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            gl.glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, None)

        self._gl_gen_fbo(1, ctypes.byref(self._gl_fbo))
        self._gl_bind_fbo(GL_FRAMEBUFFER, self._gl_fbo)
        self._gl_fbo_tex2d(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, self._gl_fbo_tex.value, 0)
        if self._gl_check_fbo(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("OpenGL offscreen framebuffer is incomplete")
        self.ok = True

    def import_pbo(self, arr: pahoe.Array) -> None:
        gl = self._gl
        ext = dlpack.export_external_buffer(arr, handle_type="opaque_fd", copy=False)
        try:
            fd = os.dup(ext.fd)
            while gl.glGetError() != GL_NO_ERROR:
                pass
            self._gl_create_mem(1, ctypes.byref(self._gl_mem))
            ded = ctypes.c_int(1 if ext.dedicated_allocation else 0)
            self._gl_mem_param_iv(self._gl_mem, GL_DEDICATED_MEMORY_OBJECT_EXT, ctypes.byref(ded))
            self._gl_import_mem_fd(self._gl_mem, ext.allocation_size, GL_HANDLE_TYPE_OPAQUE_FD_EXT, fd)
            err = gl.glGetError()
            if err != GL_NO_ERROR:
                os.close(fd)
                raise RuntimeError(f"glImportMemoryFdEXT failed: 0x{err:x}")
            gl.glGenBuffers(1, ctypes.byref(self._gl_pbo))
            gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self._gl_pbo)
            self._gl_buf_storage_mem(GL_PIXEL_UNPACK_BUFFER, ext.size, self._gl_mem, 0)
            err = gl.glGetError()
            if err != GL_NO_ERROR:
                raise RuntimeError(f"glBufferStorageMemEXT failed: 0x{err:x}")
            gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
        finally:
            ext.close()

    def render_from_pbo(self, sync_fd: int) -> np.ndarray:
        gl = self._gl
        egl_sync = None
        if sync_fd >= 0:
            if self.has_native_fence:
                attrs = (ctypes.c_int * 3)(EGL_SYNC_NATIVE_FENCE_FD_ANDROID, sync_fd, EGL_NONE)
                egl_sync = self._egl_create_sync(self._dpy, EGL_SYNC_NATIVE_FENCE_ANDROID, attrs)
                if not egl_sync:
                    os.close(sync_fd)
                    raise RuntimeError("eglCreateSyncKHR failed for SYNC_FD")
                self._egl_wait_sync(self._dpy, egl_sync, 0)
            else:
                try:
                    select.select([sync_fd], [], [], 5.0)
                finally:
                    os.close(sync_fd)
        try:
            gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self._gl_pbo)
            self._gl_active_tex(GL_TEXTURE0)
            gl.glBindTexture(GL_TEXTURE_2D, self._gl_src_tex)
            gl.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, self.w, self.h, GL_RGBA, GL_UNSIGNED_BYTE, None)
            gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
            self._gl_bind_fbo(GL_FRAMEBUFFER, self._gl_fbo)
            gl.glViewport(0, 0, self.w, self.h)
            gl.glClear(GL_COLOR_BUFFER_BIT)
            self._gl_use_prog(self._gl_prog)
            self._gl_bind_vao(self._gl_vao)
            gl.glDrawArrays(GL_TRIANGLES, 0, 3)
            gl.glFinish()
        finally:
            if egl_sync:
                self._egl_destroy_sync(self._dpy, egl_sync)
        out = np.empty((self.h, self.w, 4), dtype=np.uint8)
        gl.glReadPixels(0, 0, self.w, self.h, GL_RGBA, GL_UNSIGNED_BYTE, out.ctypes.data_as(ctypes.c_void_p))
        return out

    def close(self) -> None:
        if self._egl is None:
            return
        gl = self._gl
        if self._ctx:
            if self._gl_pbo.value:
                gl.glDeleteBuffers(1, ctypes.byref(self._gl_pbo))
            if self._gl_mem.value:
                self._gl_delete_mem(1, ctypes.byref(self._gl_mem))
            if self._gl_src_tex.value:
                gl.glDeleteTextures(1, ctypes.byref(self._gl_src_tex))
            if self._gl_fbo_tex.value:
                gl.glDeleteTextures(1, ctypes.byref(self._gl_fbo_tex))
            if self._gl_fbo.value:
                self._gl_delete_fbo(1, ctypes.byref(self._gl_fbo))
            if self._gl_vao.value:
                self._gl_delete_vao(1, ctypes.byref(self._gl_vao))
            if self._gl_prog:
                self._gl_delete_prog(self._gl_prog)
            self._egl.eglMakeCurrent(self._dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT)
            self._egl.eglDestroyContext(self._dpy, self._ctx)
            self._ctx = EGL_NO_CONTEXT
        if self._dpy:
            self._egl.eglTerminate(self._dpy)
            self._dpy = EGL_NO_DISPLAY


def _run_parent(size: int, save_path: str | None) -> int:
    w = h = size
    with pahoe.Device(0) as dev1, pahoe.Device(0) as dev2:
        caps = dlpack.capabilities(dev1)
        if not (caps.vulkan_external_memory and caps.opaque_fd_buffer):
            print("[skip] device lacks vkinterop OPAQUE_FD external buffer support")
            return 0

        sem_mode = "sync_fd" if caps.semaphore_sync_fd else "opaque_fd_timeline"
        # One-time setup & kernel cache warmup (BEFORE reset_stats()).
        y_np, x_np = np.mgrid[0:h, 0:w].astype(np.float32)
        nx_gpu = pahoe.asarray(((x_np - w * 0.5) / (w * 0.5)).astype(np.float32), device=dev1)
        ny_gpu = pahoe.asarray(((y_np - h * 0.5) / (h * 0.5)).astype(np.float32), device=dev1)

        field_shared = dlpack.empty_shareable((h, w), np.float32, device=dev1, handle_type="opaque_fd")
        rgba_ipc_shared = dlpack.empty_shareable((h, w), np.uint32, device=dev1, handle_type="opaque_fd")
        rgba_display_shared = dlpack.empty_shareable((h, w), np.uint32, device=dev1, handle_type="opaque_fd")
        copy_kern = pahoe.compile_kernel(COPY_F32_SHADER, entry="copy_f32", device=dev1)

        # Warm up Image.convert Slang kernel caches on both contexts before zero-transfer window.
        warm_rgba = dev2.create_image(16, 16, format="rgba8", usage=("transfer_src", "transfer_dst", "sampled"))
        warm_nv12 = warm_rgba.convert("nv12", matrix="bt709")
        warm_nv12_d1 = dev1.create_image(16, 16, format="nv12", usage=("transfer_src", "transfer_dst", "sampled"))
        warm_back = warm_nv12_d1.convert("rgba8", matrix="bt709")
        warm_back.close()
        warm_nv12_d1.close()
        warm_nv12.close()
        warm_rgba.close()
        dev1.sync()
        dev2.sync()

        egl_sess = _EglSession(w, h, caps.device_uuid)
        try:
            if egl_sess.ok:
                egl_sess.import_pbo(rgba_display_shared)

            # Reset stats right before the 5-stage pipeline; zero uploads/downloads allowed from here.
            dev1.reset_stats()
            dev2.reset_stats()

            # Stage 1: pahoe.Array NEP-13/18 compute on dev1.
            r = np.sqrt(nx_gpu * nx_gpu + ny_gpu * ny_gpu)
            rings = 0.5 + 0.5 * np.sin(r * 16.0 - 0.5)
            swirl = 0.5 + 0.5 * np.cos(nx_gpu * 6.0 + np.sin(ny_gpu * 5.0))
            glow = np.exp(-(r * r) * 1.4)
            field_expr = np.clip(0.50 * rings + 0.30 * swirl + 0.20 * glow, 0.0, 1.0)
            copy_kern(src=field_expr, dst=field_shared)

            # Stage 2: Cross-process zero-copy IPC worker (SCM_RIGHTS + SYNC_FD / timeline).
            ext_field = dlpack.export_external_buffer(field_shared, handle_type="opaque_fd", copy=False)
            ext_rgba = dlpack.export_external_buffer(rgba_ipc_shared, handle_type="opaque_fd", copy=False)
            parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            worker = None
            try:
                if sem_mode == "sync_fd":
                    with dlpack.export_semaphore(dev1, handle_type="sync_fd") as s_out:
                        dev1.flush_sync(signal_sem=s_out, wait=False)
                        sem_fd = s_out.export_sync_fd()
                        send_fds = [ext_field.fd, ext_rgba.fd] + ([sem_fd] if sem_fd >= 0 else [])
                        worker = subprocess.Popen(
                            [sys.executable, __file__, "--worker-fd", str(child_sock.fileno())],
                            pass_fds=(child_sock.fileno(),),
                        )
                        child_sock.close()
                        _send_msg(
                            parent_sock,
                            {"w": w, "h": h, "handle_type": "opaque_fd", "sem_mode": sem_mode, "has_sem_fd": sem_fd >= 0},
                            send_fds,
                        )
                        if sem_fd >= 0:
                            os.close(sem_fd)
                    w_meta, w_fds = _recv_msg(parent_sock)
                    try:
                        if w_meta["has_sync_fd"] and w_fds:
                            with dlpack.import_semaphore(w_fds[0], device=dev1, handle_type="sync_fd") as s_in:
                                dev1.flush_sync(wait_sem=s_in, wait=True)
                        else:
                            dev1.sync()
                    finally:
                        _close_fds(w_fds)
                else:
                    with dlpack.export_semaphore(dev1, timeline=True, initial_value=0, handle_type="opaque_fd") as tl_sem:
                        dev1.flush_sync(signal_sem=tl_sem, signal_value=1, wait=False)
                        worker = subprocess.Popen(
                            [sys.executable, __file__, "--worker-fd", str(child_sock.fileno())],
                            pass_fds=(child_sock.fileno(),),
                        )
                        child_sock.close()
                        _send_msg(
                            parent_sock,
                            {"w": w, "h": h, "handle_type": "opaque_fd", "sem_mode": sem_mode, "has_sem_fd": True},
                            [ext_field.fd, ext_rgba.fd, tl_sem.fd],
                        )
                        w_meta, w_fds = _recv_msg(parent_sock)
                        _close_fds(w_fds)
                        dev1.flush_sync(wait_sem=tl_sem, wait_value=2, wait=True)
                assert worker.wait(timeout=30) == 0, "IPC worker exited non-zero"
            finally:
                ext_field.close()
                ext_rgba.close()
                parent_sock.close()
                if child_sock.fileno() >= 0:
                    child_sock.close()

            worker_up = int(w_meta["uploads"])
            worker_dn = int(w_meta["downloads"])
            worker_disp = int(w_meta["dispatches"])
            assert worker_up == 0 and worker_dn == 0 and worker_disp > 0, f"IPC worker transfer violation: {w_meta}"

            # Stage 3: Same-process kDLVulkan DLPack v1.0 (dev1 -> dev2).
            cap = rgba_ipc_shared.__dlpack__(dl_device=(dlpack.DLPACK_DEVICE_VULKAN, dev1.index), copy=False)
            rgba_dev2 = dlpack.import_vulkan_dlpack(cap, device=dev2)

            # Stage 4: pahoe.Image multi-plane NV12 + DMA_BUF export/import (dev2 -> dev1).
            img_rgba_d2 = dev2.create_image(w, h, format="rgba8", usage=("transfer_src", "transfer_dst", "sampled"))
            img_nv12_d2 = None
            ext_nv12 = None
            nv12_d1 = None
            rgba_back_d1 = None
            nv12_handle = "unknown"
            nv12_modifier = 0
            try:
                img_rgba_d2.from_buffer(rgba_dev2.buffer)
                img_nv12_d2 = img_rgba_d2.convert("nv12", matrix="bt709")
                ext_nv12 = img_nv12_d2.export_image()
                nv12_handle = ext_nv12.handle_type
                nv12_modifier = int(ext_nv12.drm_modifier)
                dev2.sync()
                nv12_d1 = dev1.import_image(ext_nv12)
                rgba_back_d1 = nv12_d1.convert("rgba8", matrix="bt709")
                rgba_back_d1.to_buffer(buffer=rgba_display_shared.buffer)
            finally:
                if rgba_back_d1 is not None:
                    rgba_back_d1.close()
                if nv12_d1 is not None:
                    nv12_d1.close()
                if ext_nv12 is not None:
                    ext_nv12.close()
                if img_nv12_d2 is not None:
                    img_nv12_d2.close()
                img_rgba_d2.close()

            # Stage 5: Vulkan -> EGL/OpenGL 4.5 PBO texture render (via SYNC_FD).
            egl_rendered = False
            sync_fd_to_gl = -1
            if egl_sess.ok and caps.semaphore_sync_fd:
                with dlpack.export_semaphore(dev1, handle_type="sync_fd") as display_sem:
                    dev1.flush_sync(signal_sem=display_sem, wait=False)
                    sync_fd_to_gl = display_sem.export_sync_fd()
            else:
                dev1.sync()

            # Stage 6: Strict zero-host-transfer audit BEFORE any verification readback.
            s1 = dev1.stats()
            s2 = dev2.stats()
            assert s1.uploads == 0 and s1.downloads == 0 and s1.dispatches > 0, f"dev1 transfer violation: {s1}"
            assert s2.uploads == 0 and s2.downloads == 0 and s2.dispatches > 0, f"dev2 transfer violation: {s2}"

            if egl_sess.ok:
                out_rgba = egl_sess.render_from_pbo(sync_fd_to_gl)
                egl_rendered = True
            else:
                if sync_fd_to_gl >= 0:
                    os.close(sync_fd_to_gl)
                out_rgba = rgba_display_shared.to_numpy().view(np.uint8).reshape(h, w, 4)

            _, expected_rgba = _cpu_field_and_colormap(w, h)
            assert int(out_rgba[..., 3].min()) == 255, "expected opaque alpha channel"
            rgb_mae = float(np.mean(np.abs(out_rgba[..., :3].astype(np.float32) - expected_rgba[..., :3].astype(np.float32)))) / 255.0
            assert rgb_mae < 4.0 / 255.0, f"RGB MAE too high after NV12 roundtrip: {rgb_mae:.6f}"

            if save_path:
                _write_png_rgb(save_path, out_rgba)

            renderer_label = repr(egl_sess.renderer) if egl_rendered else "n/a"
            print(
                f"[ok] size={w}x{h} sem={sem_mode} nv12_handle={nv12_handle} "
                f"modifier=0x{nv12_modifier:x} egl={egl_rendered} "
                f"renderer={renderer_label}"
            )
            print(
                f"[ok] zero host transfers: dev1(up={s1.uploads}, dn={s1.downloads}, disp={s1.dispatches}) "
                f"worker(up={worker_up}, dn={worker_dn}, disp={worker_disp}) "
                f"dev2(up={s2.uploads}, dn={s2.downloads}, disp={s2.dispatches}) "
                f"rgb_mae={rgb_mae:.5f}"
            )
            if save_path:
                print(f"[ok] saved {save_path}")
            print("all_in_one_interop_showcase.py OK")
            return 0
        finally:
            egl_sess.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="All-in-One zero-copy Vulkan interop showcase")
    ap.add_argument("--size", type=int, default=128, help="Square frame size (even, >= 16)")
    ap.add_argument("--save", type=str, default=None, help="Optional PNG output path (stdlib zlib)")
    ap.add_argument("--worker-fd", type=int, default=-1, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker_fd >= 0:
        return _run_worker(args.worker_fd)
    if args.size < 16 or (args.size % 2) != 0:
        raise SystemExit("--size must be an even integer >= 16")
    return _run_parent(args.size, args.save)


if __name__ == "__main__":
    raise SystemExit(main())
