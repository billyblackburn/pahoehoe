"""Zero-copy Vulkan compute -> EGL/OpenGL texture render via ``vkinterop``.

Stepping in for: CPU readbacks between Vulkan image processing and an OpenGL/EGL
display pipeline. Standard DLPack cannot hand a GPU buffer or a Linux ``sync_file``
fence to EGL/OpenGL. This standalone script lazily loads ``libEGL.so.1`` and
``libGL.so.1`` via ``ctypes`` (zero vendor SDK deps in ``pahoehoe`` core) and runs:

1. Upload a synthetic 256x256 float32 image to Vulkan once (setup).
2. Precompute FFT Gaussian/Sobel filter spectra on Vulkan, then call
   ``dev.reset_stats()``.
3. Run 3 pipelined frames strictly on GPU with zero host copies:
   - Vulkan: sample compute workload (``pahoe.fft`` 2D Gaussian blur + Sobel edge
     magnitude + custom Slang RGBA8 packer) writing into a shareable
     ``OPAQUE_FD`` ``pahoe.Array``.
   - Sync: ``dev.flush_sync(..., wait=False)`` + one-shot ``SYNC_FD`` fence
     imported via ``EGL_ANDROID_native_fence_sync`` (``eglWaitSyncKHR``).
   - OpenGL 4.5 core: imports the shared buffer as a ``GL_PIXEL_UNPACK_BUFFER``
     (PBO), copies GPU->GPU into an ``RGBA8`` texture via ``glTexSubImage2D``,
     and renders a fullscreen textured quad into an offscreen FBO.
   - Return sync: GL signals a binary ``OPAQUE_FD`` semaphore consumed by the
     next frame's Vulkan submit so ``shared`` is never overwritten mid-read.
4. Assert ``dev.stats()`` recorded ``uploads == 0`` and ``downloads == 0``
   across the entire 3-frame compute-to-render loop before reading back the FBO
   for verification (and optional PNG output via ``--save``).

Run:
    python examples/integrations/dlpack/vulkan_compute_to_egl_texture.py
    python examples/integrations/dlpack/vulkan_compute_to_egl_texture.py --save out.png
"""

from __future__ import annotations

import argparse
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

# OpenGL constants
GL_NO_ERROR = 0
GL_RENDERER = 0x1F01
GL_NUM_EXTENSIONS = 0x821D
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
GL_LAYOUT_GENERAL_EXT = 0x958D

PACK_RGBA_SHADER = """
[[vk::binding(0, 0)]] StructuredBuffer<float> blur;
[[vk::binding(1, 0)]] StructuredBuffer<float> edges;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> rgba;
struct P { uint n; float edge_gain; float blur_mix; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(64, 1, 1)]
void pack_rgba(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    float b = clamp(blur[i], 0.0f, 1.0f);
    float e = clamp(edges[i] * pc.edge_gain, 0.0f, 1.0f);
    float r = clamp(b * pc.blur_mix + e * 0.95f, 0.0f, 1.0f);
    float g = clamp(b * (pc.blur_mix * 0.85f) + e * 0.55f, 0.0f, 1.0f);
    float bl = clamp(b * (0.25f + 0.65f * pc.blur_mix) + e * 0.15f, 0.0f, 1.0f);
    uint ur = uint(r * 255.0f + 0.5f);
    uint ug = uint(g * 255.0f + 0.5f);
    uint ub = uint(bl * 255.0f + 0.5f);
    rgba[i] = ur | (ug << 8u) | (ub << 16u) | (0xFFu << 24u);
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
    gl.glGenTextures.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
    gl.glGenTextures.restype = None
    gl.glDeleteTextures.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
    gl.glDeleteTextures.restype = None
    gl.glBindTexture.argtypes = [ctypes.c_uint, ctypes.c_uint]
    gl.glBindTexture.restype = None
    gl.glTexParameteri.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_int]
    gl.glTexParameteri.restype = None
    gl.glTexImage2D.argtypes = [
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
    ]
    gl.glTexImage2D.restype = None
    gl.glTexSubImage2D.argtypes = [
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
    ]
    gl.glTexSubImage2D.restype = None
    gl.glViewport.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    gl.glViewport.restype = None
    gl.glClear.argtypes = [ctypes.c_uint]
    gl.glClear.restype = None
    gl.glDrawArrays.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_int]
    gl.glDrawArrays.restype = None
    gl.glReadPixels.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
    ]
    gl.glReadPixels.restype = None
    return egl, gl


def _proc(egl, name: bytes, restype, *argtypes):
    addr = egl.eglGetProcAddress(name)
    if not addr:
        return None
    return ctypes.CFUNCTYPE(restype, *argtypes)(addr)


def _synthetic_image(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h * 0.5, w * 0.5
    r = np.hypot(xx - cx, yy - cy)
    rings = 0.5 + 0.5 * np.cos(r * 0.25)
    checker = (((xx // 16).astype(np.int32) + (yy // 16).astype(np.int32)) & 1).astype(np.float32)
    cross = ((np.abs(xx - cx) < 6.0) | (np.abs(yy - cy) < 6.0)).astype(np.float32)
    img = 0.45 * rings + 0.35 * checker + 0.20 * cross
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def _build_kernel_padded(kernel: np.ndarray, h: int, w: int) -> np.ndarray:
    padded = np.zeros((h, w), dtype=np.float32)
    kh, kw = kernel.shape
    padded[:kh, :kw] = kernel
    return np.roll(padded, (-(kh // 2), -(kw // 2)), axis=(0, 1))


def _pack_rgba_cpu(blur: np.ndarray, edges: np.ndarray, edge_gain: float, blur_mix: float) -> np.ndarray:
    b = np.clip(blur, 0.0, 1.0)
    e = np.clip(edges * edge_gain, 0.0, 1.0)
    r = np.clip(b * blur_mix + e * 0.95, 0.0, 1.0)
    g = np.clip(b * (blur_mix * 0.85) + e * 0.55, 0.0, 1.0)
    bl = np.clip(b * (0.25 + 0.65 * blur_mix) + e * 0.15, 0.0, 1.0)
    out = np.empty((*blur.shape, 4), dtype=np.uint8)
    out[..., 0] = (r * 255.0 + 0.5).astype(np.uint8)
    out[..., 1] = (g * 255.0 + 0.5).astype(np.uint8)
    out[..., 2] = (bl * 255.0 + 0.5).astype(np.uint8)
    out[..., 3] = 255
    return out


def _compile_program(egl, gl):
    gl_create_shader = _proc(egl, b"glCreateShader", ctypes.c_uint, ctypes.c_uint)
    gl_shader_source = _proc(
        egl,
        b"glShaderSource",
        None,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_int),
    )
    gl_compile_shader = _proc(egl, b"glCompileShader", None, ctypes.c_uint)
    gl_get_shader_iv = _proc(
        egl, b"glGetShaderiv", None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)
    )
    gl_get_shader_log = _proc(
        egl, b"glGetShaderInfoLog", None, ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_char_p
    )
    gl_delete_shader = _proc(egl, b"glDeleteShader", None, ctypes.c_uint)
    gl_create_program = _proc(egl, b"glCreateProgram", ctypes.c_uint)
    gl_attach_shader = _proc(egl, b"glAttachShader", None, ctypes.c_uint, ctypes.c_uint)
    gl_link_program = _proc(egl, b"glLinkProgram", None, ctypes.c_uint)
    gl_get_program_iv = _proc(
        egl, b"glGetProgramiv", None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)
    )
    gl_get_program_log = _proc(
        egl, b"glGetProgramInfoLog", None, ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_char_p
    )

    def _build_shader(stage: int, src: bytes) -> int:
        sh = gl_create_shader(stage)
        arr = (ctypes.c_char_p * 1)(src)
        gl_shader_source(sh, 1, arr, None)
        gl_compile_shader(sh)
        ok = ctypes.c_int(0)
        gl_get_shader_iv(sh, GL_COMPILE_STATUS, ctypes.byref(ok))
        if not ok.value:
            buf = ctypes.create_string_buffer(2048)
            gl_get_shader_log(sh, 2048, None, buf)
            gl_delete_shader(sh)
            raise RuntimeError(f"GL shader compile failed: {buf.value.decode('utf-8', 'replace')}")
        return sh

    vs = _build_shader(GL_VERTEX_SHADER, VS_SRC)
    fs = _build_shader(GL_FRAGMENT_SHADER, FS_SRC)
    prog = gl_create_program()
    gl_attach_shader(prog, vs)
    gl_attach_shader(prog, fs)
    gl_link_program(prog)
    gl_delete_shader(vs)
    gl_delete_shader(fs)
    ok = ctypes.c_int(0)
    gl_get_program_iv(prog, GL_LINK_STATUS, ctypes.byref(ok))
    if not ok.value:
        buf = ctypes.create_string_buffer(2048)
        gl_get_program_log(prog, 2048, None, buf)
        raise RuntimeError(f"GL program link failed: {buf.value.decode('utf-8', 'replace')}")
    return prog


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-copy Vulkan compute -> EGL/OpenGL texture demo")
    parser.add_argument("--save", type=str, default=None, help="Optional output PNG path for the last rendered frame")
    parser.add_argument("--size", type=int, default=256, help="Square image width/height (default: 256)")
    parser.add_argument("--frames", type=int, default=3, help="Number of pipelined frames (default: 3)")
    args = parser.parse_args()

    h = w = int(args.size)
    n_frames = max(1, int(args.frames))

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
    gl_pbo = ctypes.c_uint(0)
    gl_src_tex = ctypes.c_uint(0)
    gl_fbo_tex = ctypes.c_uint(0)
    gl_fbo = ctypes.c_uint(0)
    gl_vao = ctypes.c_uint(0)
    gl_prog = 0
    gl_sems: list[ctypes.c_uint] = []
    gl_delete_mem = None
    gl_delete_sem = None
    gl_delete_fbo = None
    gl_delete_vao = None
    gl_delete_prog = None
    buf_fd = -1
    sem_fd = -1

    try:
        egl_exts = set((egl.eglQueryString(dpy, EGL_EXTENSIONS) or b"").decode("ascii", "replace").split())
        if not egl.eglBindAPI(EGL_OPENGL_API):
            print("[skip] eglBindAPI(EGL_OPENGL_API) unsupported")
            return 0

        cfg_attrs = (ctypes.c_int * 5)(EGL_SURFACE_TYPE, 0, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE)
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

        renderer = (gl.glGetString(GL_RENDERER) or b"?").decode("utf-8", "replace")
        gl_get_stringi = _proc(egl, b"glGetStringi", ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint)
        num_exts = ctypes.c_int(0)
        gl.glGetIntegerv(GL_NUM_EXTENSIONS, ctypes.byref(num_exts))
        gl_exts = (
            {(gl_get_stringi(0x1F03, i) or b"").decode("ascii", "replace") for i in range(num_exts.value)}
            if gl_get_stringi is not None
            else set()
        )
        gl_get_ubyi = _proc(
            egl, b"glGetUnsignedBytei_vEXT", None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_ubyte)
        )
        gl_create_mem = _proc(egl, b"glCreateMemoryObjectsEXT", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        gl_delete_mem = _proc(egl, b"glDeleteMemoryObjectsEXT", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        gl_mem_param_iv = _proc(
            egl, b"glMemoryObjectParameterivEXT", None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)
        )
        gl_import_mem_fd = _proc(
            egl, b"glImportMemoryFdEXT", None, ctypes.c_uint, ctypes.c_ulonglong, ctypes.c_uint, ctypes.c_int
        )
        gl_buf_storage_mem = _proc(
            egl, b"glBufferStorageMemEXT", None, ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_uint, ctypes.c_ulonglong
        )
        gl_gen_sem = _proc(egl, b"glGenSemaphoresEXT", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        gl_delete_sem = _proc(egl, b"glDeleteSemaphoresEXT", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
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
        gl_gen_fbo = _proc(egl, b"glGenFramebuffers", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        gl_delete_fbo = _proc(egl, b"glDeleteFramebuffers", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        gl_bind_fbo = _proc(egl, b"glBindFramebuffer", None, ctypes.c_uint, ctypes.c_uint)
        gl_fbo_tex2d = _proc(
            egl,
            b"glFramebufferTexture2D",
            None,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_int,
        )
        gl_check_fbo = _proc(egl, b"glCheckFramebufferStatus", ctypes.c_uint, ctypes.c_uint)
        gl_gen_vao = _proc(egl, b"glGenVertexArrays", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        gl_delete_vao = _proc(egl, b"glDeleteVertexArrays", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
        gl_bind_vao = _proc(egl, b"glBindVertexArray", None, ctypes.c_uint)
        gl_use_prog = _proc(egl, b"glUseProgram", None, ctypes.c_uint)
        gl_delete_prog = _proc(egl, b"glDeleteProgram", None, ctypes.c_uint)
        gl_get_uniform = _proc(egl, b"glGetUniformLocation", ctypes.c_int, ctypes.c_uint, ctypes.c_char_p)
        gl_uniform1i = _proc(egl, b"glUniform1i", None, ctypes.c_int, ctypes.c_int)
        gl_active_tex = _proc(egl, b"glActiveTexture", None, ctypes.c_uint)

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
            gl_gen_fbo,
            gl_delete_fbo,
            gl_bind_fbo,
            gl_fbo_tex2d,
            gl_check_fbo,
            gl_gen_vao,
            gl_delete_vao,
            gl_bind_vao,
            gl_use_prog,
            gl_delete_prog,
            gl_get_uniform,
            gl_uniform1i,
            gl_active_tex,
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

        # Build OpenGL texture, offscreen FBO, and fullscreen triangle program.
        gl_prog = _compile_program(egl, gl)
        gl_use_prog(gl_prog)
        loc_tex = gl_get_uniform(gl_prog, b"u_tex")
        gl_uniform1i(loc_tex, 0)
        gl_gen_vao(1, ctypes.byref(gl_vao))
        gl_bind_vao(gl_vao)

        for tex in (gl_src_tex, gl_fbo_tex):
            gl.glGenTextures(1, ctypes.byref(tex))
            gl.glBindTexture(GL_TEXTURE_2D, tex)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            gl.glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, None)

        gl_gen_fbo(1, ctypes.byref(gl_fbo))
        gl_bind_fbo(GL_FRAMEBUFFER, gl_fbo)
        gl_fbo_tex2d(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, gl_fbo_tex.value, 0)
        if gl_check_fbo(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("OpenGL offscreen framebuffer is incomplete")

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
                f"(size={w}x{h}, frames={n_frames}, sync_fd={caps.semaphore_sync_fd}, "
                f"egl_native_fence={has_native_fence})"
            )

            # Setup (one-time upload before reset_stats): image + FFT filter spectra.
            img_np = _synthetic_image(h, w)
            coords = np.arange(-4, 5, dtype=np.float32)
            gauss = np.exp(-(coords[:, None] ** 2 + coords[None, :] ** 2) / (2.0 * 1.6**2))
            gauss = (gauss / gauss.sum()).astype(np.float32)
            sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
            sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

            img_gpu = pahoe.asarray(img_np, device=dev)
            gauss_gpu = pahoe.asarray(_build_kernel_padded(gauss, h, w), device=dev)
            sx_gpu = pahoe.asarray(_build_kernel_padded(sobel_x, h, w), device=dev)
            sy_gpu = pahoe.asarray(_build_kernel_padded(sobel_y, h, w), device=dev)
            shared_rgba = dlpack.empty_shareable((h, w), np.uint32, device=dev, handle_type="opaque_fd")
            pack_kern = pahoe.compile_kernel(PACK_RGBA_SHADER, device=dev)

            # Import shared RGBA8 buffer into OpenGL once as a Pixel Unpack Buffer (PBO).
            ext_buf = dlpack.export_external_buffer(shared_rgba, handle_type="opaque_fd", copy=False)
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
                buf_fd = -1
                gl.glGenBuffers(1, ctypes.byref(gl_pbo))
                gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, gl_pbo)
                gl_buf_storage_mem(GL_PIXEL_UNPACK_BUFFER, ext_buf.size, gl_mem, 0)
                err = gl.glGetError()
                if err != GL_NO_ERROR:
                    raise RuntimeError(f"glBufferStorageMemEXT failed: GL error 0x{err:x}")
                gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
            finally:
                ext_buf.close()

            # Precompute filter spectra and warm up FFT kernel/twiddle caches before measuring stats.
            g_spec = pahoe.fft.rfft2(gauss_gpu)
            sx_spec = pahoe.fft.rfft2(sx_gpu)
            sy_spec = pahoe.fft.rfft2(sy_gpu)
            _warm_img_spec = pahoe.fft.rfft2(img_gpu)
            _warm_blur = pahoe.fft.irfft2(_warm_img_spec * g_spec, s=(h, w))
            _warm_b_spec = pahoe.fft.rfft2(_warm_blur)
            _warm_gx = pahoe.fft.irfft2(_warm_b_spec * sx_spec, s=(h, w))
            _warm_edges = pahoe.sqrt(_warm_gx * _warm_gx)
            pack_kern(blur=_warm_blur, edges=_warm_edges, rgba=shared_rgba, edge_gain=1.0, blur_mix=1.0)
            dev.sync()

            # Start zero-copy measurement window: zero uploads and zero downloads allowed from here.
            dev.reset_stats()
            sync_mode = "sync_fd" if caps.semaphore_sync_fd else "fence"
            prev_g2v_sem = None
            last_gain = 1.0
            last_mix = 1.0
            keep_g2v_sems = []

            for frame in range(n_frames):
                edge_gain = 1.2 + 0.6 * float(frame)
                blur_mix = max(0.25, 0.85 - 0.25 * float(frame))
                last_gain, last_mix = edge_gain, blur_mix

                # Stage 1 (Vulkan): 2D FFT Gaussian blur -> Sobel edge magnitude -> RGBA8 pack
                img_spec = pahoe.fft.rfft2(img_gpu)
                blur = pahoe.fft.irfft2(img_spec * g_spec, s=(h, w))
                b_spec = pahoe.fft.rfft2(blur)
                gx = pahoe.fft.irfft2(b_spec * sx_spec, s=(h, w))
                gy = pahoe.fft.irfft2(b_spec * sy_spec, s=(h, w))
                edges = pahoe.sqrt(gx * gx + gy * gy)
                pack_kern(blur=blur, edges=edges, rgba=shared_rgba, edge_gain=edge_gain, blur_mix=blur_mix)

                # Stage 2 (Vulkan -> EGL/GL sync): async flush_sync(wait=False) + SYNC_FD fence
                if caps.semaphore_sync_fd:
                    with dlpack.export_semaphore(dev, handle_type="sync_fd") as sync_sem:
                        dev.flush_sync(wait_sem=prev_g2v_sem, signal_sem=sync_sem, wait=False)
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
                    dev.flush_sync(wait_sem=prev_g2v_sem, wait=True)

                # Stage 3 (OpenGL GPU-only): PBO -> RGBA8 texture -> fullscreen quad into offscreen FBO
                gl_active_tex(GL_TEXTURE0)
                gl.glBindTexture(GL_TEXTURE_2D, gl_src_tex)
                gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, gl_pbo)
                gl.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, ctypes.c_void_p(0))
                gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

                gl_bind_fbo(GL_FRAMEBUFFER, gl_fbo)
                gl.glViewport(0, 0, w, h)
                gl.glClear(GL_COLOR_BUFFER_BIT)
                gl_use_prog(gl_prog)
                gl_bind_vao(gl_vao)
                gl.glDrawArrays(GL_TRIANGLES, 0, 3)

                # Stage 4 (GL -> Vulkan return fence before next frame overwrites shared_rgba)
                if frame + 1 < n_frames:
                    if caps.semaphore_opaque_fd:
                        sem_g2v = dlpack.export_semaphore(dev, timeline=False, handle_type="opaque_fd")
                        sem_fd = os.dup(sem_g2v.fd)
                        gl_sem = ctypes.c_uint(0)
                        gl_gen_sem(1, ctypes.byref(gl_sem))
                        gl_import_sem_fd(gl_sem, GL_HANDLE_TYPE_OPAQUE_FD_EXT, sem_fd)
                        err = gl.glGetError()
                        if err != GL_NO_ERROR:
                            sem_g2v.close()
                            raise RuntimeError(f"glImportSemaphoreFdEXT failed: GL error 0x{err:x}")
                        sem_fd = -1
                        gl_sems.append(gl_sem)
                        gl_signal_sem(gl_sem, 1, ctypes.byref(gl_pbo), 0, None, None)
                        gl.glFlush()
                        prev_g2v_sem = sem_g2v
                        keep_g2v_sems.append(sem_g2v)
                    else:
                        gl.glFinish()
                        prev_g2v_sem = None

            # Snapshot Device.stats() BEFORE any verification readback!
            st = dev.stats()
            print(
                f"[ok] {n_frames} pipelined frames ({sync_mode}): "
                f"dispatches={st.dispatches}, uploads={st.uploads} ({st.upload_bytes} B), "
                f"downloads={st.downloads} ({st.download_bytes} B)"
            )
            assert st.dispatches > 0
            assert st.uploads == 0 and st.upload_bytes == 0, f"Unexpected host uploads: {st}"
            assert st.downloads == 0 and st.download_bytes == 0, f"Unexpected host downloads: {st}"

            # Verification readback while VkDevice is still live (NVIDIA invalidates
            # shared GL/EGL context state if VkDevice is destroyed before GL teardown).
            gl.glFinish()
            dev.sync()
            rendered = np.empty((h, w, 4), dtype=np.uint8)
            gl_bind_fbo(GL_FRAMEBUFFER, gl_fbo)
            gl.glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, rendered.ctypes.data_as(ctypes.c_void_p))
            gl.glFinish()

            for s in gl_sems:
                if s.value and gl_delete_sem is not None:
                    gl_delete_sem(1, ctypes.byref(s))
            gl_sems.clear()
            if gl_pbo.value:
                gl.glDeleteBuffers(1, ctypes.byref(gl_pbo))
                gl_pbo = ctypes.c_uint(0)
            if gl_mem.value and gl_delete_mem is not None:
                gl_delete_mem(1, ctypes.byref(gl_mem))
                gl_mem = ctypes.c_uint(0)
            gl.glFinish()
            for sem in keep_g2v_sems:
                sem.close()

        ref_spec = np.fft.rfft2(img_np)
        ref_blur = np.fft.irfft2(ref_spec * np.fft.rfft2(_build_kernel_padded(gauss, h, w)), s=(h, w))
        ref_b_spec = np.fft.rfft2(ref_blur)
        ref_gx = np.fft.irfft2(ref_b_spec * np.fft.rfft2(_build_kernel_padded(sobel_x, h, w)), s=(h, w))
        ref_gy = np.fft.irfft2(ref_b_spec * np.fft.rfft2(_build_kernel_padded(sobel_y, h, w)), s=(h, w))
        ref_edges = np.sqrt(ref_gx * ref_gx + ref_gy * ref_gy)
        ref_rgba = _pack_rgba_cpu(ref_blur, ref_edges, last_gain, last_mix)

        max_err = int(np.max(np.abs(rendered.astype(np.int32) - ref_rgba.astype(np.int32))))
        assert max_err <= 2, f"Rendered FBO differed from NumPy FFT reference: max_err={max_err}"
        print(f"[ok] GL FBO readback verified vs NumPy FFT reference (max_abs_err={max_err} / 255 LSB)")

        if args.save:
            from PIL import Image

            Image.fromarray(rendered, mode="RGBA").save(args.save)
            print(f"[ok] saved rendered frame to {args.save}")
    finally:
        if buf_fd >= 0:
            os.close(buf_fd)
        if sem_fd >= 0:
            os.close(sem_fd)
        if ctx:
            if gl_pbo.value:
                gl.glDeleteBuffers(1, ctypes.byref(gl_pbo))
            if gl_src_tex.value:
                gl.glDeleteTextures(1, ctypes.byref(gl_src_tex))
            if gl_fbo_tex.value:
                gl.glDeleteTextures(1, ctypes.byref(gl_fbo_tex))
            if gl_fbo.value and gl_delete_fbo is not None:
                gl_delete_fbo(1, ctypes.byref(gl_fbo))
            if gl_vao.value and gl_delete_vao is not None:
                gl_delete_vao(1, ctypes.byref(gl_vao))
            if gl_prog and gl_delete_prog is not None:
                gl_delete_prog(gl_prog)
            if gl_mem.value and gl_delete_mem is not None:
                gl_delete_mem(1, ctypes.byref(gl_mem))
            for s in gl_sems:
                if s.value and gl_delete_sem is not None:
                    gl_delete_sem(1, ctypes.byref(s))
            gl.glFinish()
            egl.eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT)
            egl.eglDestroyContext(dpy, ctx)
        egl.eglTerminate(dpy)

    print("vulkan_compute_to_egl_texture.py OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
