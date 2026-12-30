"""4-stage zero-copy GPU pipeline: Vulkan compute -> CUDA/PyTorch/CuPy -> EGL/OpenGL.

Stepping in for: host-staged ``.to_numpy()`` copies between Vulkan compute,
CUDA ML runtimes (PyTorch / CuPy), and OpenGL/EGL rendering. No vendor SDK is
imported by ``pahoehoe`` core — this standalone example lazily loads
``libcuda.so.1``, optional ``torch`` / ``cupy``, and ``libEGL.so.1`` /
``libGL.so.1`` via ``ctypes``.

Pipeline stages (after one-time setup upload and ``dev.reset_stats()``):
  1. Vulkan (``pahoehoe``): 2D FFT Gaussian blur + Sobel edge magnitude ->
     shareable ``OPAQUE_FD`` ``shared_feat`` ``(2, H, W)`` float32 buffer;
     signals timeline semaphore value ``1`` via ``flush_sync(wait=False)``.
  2. CUDA (``__cuda_array_interface__`` v3): waits on timeline value ``1`` on a
     non-blocking ``CUstream``, then runs one of:
       - ``pytorch_zero_copy``: ``torch.as_tensor`` on both ``shared_feat`` and
         ``shared_rgba`` (zero copy, verified via ``data_ptr()``) packs RGBA8.
       - ``cupy_zero_copy``: ``cp.cuda.UnownedMemory`` packs RGBA8 in place.
       - ``cuda_driver_d2d``: validates ``__cuda_array_interface__``, copies
         ``shared_feat -> shared_feat_cu`` via ``cuMemcpyDtoDAsync_v2``, and
         hands back to Vulkan Slang ``pack_rgba`` on timeline value ``2``.
  3. Optional EGL/OpenGL 4.5 core display (when a matching UUID GL context is
     available): imports ``shared_rgba`` as a ``GL_PIXEL_UNPACK_BUFFER`` (PBO),
     synchronizes GPU-side via ``SYNC_FD`` + ``EGL_ANDROID_native_fence_sync``,
     copies GPU->GPU into an ``RGBA8`` texture, and renders a fullscreen quad
     into an offscreen FBO.
  4. Zero-transfer proof: asserts ``dev.stats()`` has ``dispatches > 0``,
     ``uploads == 0``, and ``downloads == 0`` before any verification readback.

Run:
    python examples/integrations/dlpack/zero_copy_pipeline_cuda_egl.py
    python examples/integrations/dlpack/zero_copy_pipeline_cuda_egl.py --save out.png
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

# CUDA Driver API constants
CUDA_SUCCESS = 0
CU_STREAM_NON_BLOCKING = 1
CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD = 1
CUDA_EXTERNAL_MEMORY_DEDICATED = 1
CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD = 9

# EGL / OpenGL constants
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

EDGE_GAIN = 1.8
BLUR_MIX = 0.55

WRITE_FEAT_SHADER = """
[[vk::binding(0, 0)]] StructuredBuffer<float> blur;
[[vk::binding(1, 0)]] StructuredBuffer<float> edges;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> feat;
struct P { uint n; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(64, 1, 1)]
void write_feat(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    feat[i] = blur[i];
    feat[pc.n + i] = edges[i];
}
"""

PACK_RGBA_FROM_FEAT_SHADER = """
[[vk::binding(0, 0)]] StructuredBuffer<float> feat;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> rgba;
struct P { uint n; float edge_gain; float blur_mix; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")] [numthreads(64, 1, 1)]
void pack_rgba_feat(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    float b = clamp(feat[i], 0.0f, 1.0f);
    float e = clamp(feat[pc.n + i] * pc.edge_gain, 0.0f, 1.0f);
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


class _CUuuid(ctypes.Structure):
    _fields_ = [("bytes", ctypes.c_ubyte * 16)]


class _CudaExtMemHandleUnion(ctypes.Union):
    _fields_ = [
        ("fd", ctypes.c_int),
        ("win32_handle", ctypes.c_void_p * 2),
        ("nvSciBufObject", ctypes.c_void_p),
    ]


class _CUDA_EXTERNAL_MEMORY_HANDLE_DESC(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle", _CudaExtMemHandleUnion),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _CUDA_EXTERNAL_MEMORY_BUFFER_DESC(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_ulonglong),
        ("size", ctypes.c_ulonglong),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _CudaExtSemHandleUnion(ctypes.Union):
    _fields_ = [
        ("fd", ctypes.c_int),
        ("win32_handle", ctypes.c_void_p * 2),
        ("nvSciSyncObj", ctypes.c_void_p),
    ]


class _CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle", _CudaExtSemHandleUnion),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _FenceParams(ctypes.Structure):
    _fields_ = [("value", ctypes.c_ulonglong)]


class _KeyedMutexParams(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_ulonglong),
        ("timeoutMs", ctypes.c_uint),
    ]


class _ExtSemParamsUnion(ctypes.Structure):
    _fields_ = [
        ("fence", _FenceParams),
        ("nvSciSync", ctypes.c_void_p),
        ("keyedMutex", _KeyedMutexParams),
        ("reserved", ctypes.c_uint * 12),
    ]


class _CUDA_EXTERNAL_SEMAPHORE_PARAMS(ctypes.Structure):
    _fields_ = [
        ("params", _ExtSemParamsUnion),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint * 16),
    ]


class _CudaArrayView:
    """Minimal ``__cuda_array_interface__`` v3 view over an imported ``CUdeviceptr``."""

    def __init__(self, ptr: int, shape: tuple[int, ...], dtype: np.dtype):
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": np.dtype(dtype).str,
            "data": (int(ptr), False),
            "version": 3,
        }


def _load_cuda():
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    lib.cuInit.argtypes = [ctypes.c_uint]
    lib.cuInit.restype = ctypes.c_int
    lib.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    lib.cuGetErrorName.restype = ctypes.c_int
    lib.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.cuDeviceGetCount.restype = ctypes.c_int
    lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.cuDeviceGet.restype = ctypes.c_int
    lib.cuDeviceGetUuid.argtypes = [ctypes.POINTER(_CUuuid), ctypes.c_int]
    lib.cuDeviceGetUuid.restype = ctypes.c_int
    lib.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
    lib.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
    lib.cuDevicePrimaryCtxRelease.argtypes = [ctypes.c_int]
    lib.cuDevicePrimaryCtxRelease.restype = ctypes.c_int
    lib.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
    lib.cuCtxSetCurrent.restype = ctypes.c_int
    lib.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    lib.cuStreamCreate.restype = ctypes.c_int
    # Use the 64-bit CUdeviceptr ABI (_v2) symbols on modern drivers.
    lib.cuStreamDestroy = getattr(lib, "cuStreamDestroy_v2", lib.cuStreamDestroy)
    lib.cuStreamDestroy.argtypes = [ctypes.c_void_p]
    lib.cuStreamDestroy.restype = ctypes.c_int
    lib.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
    lib.cuStreamSynchronize.restype = ctypes.c_int
    lib.cuImportExternalMemory.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_CUDA_EXTERNAL_MEMORY_HANDLE_DESC),
    ]
    lib.cuImportExternalMemory.restype = ctypes.c_int
    lib.cuDestroyExternalMemory.argtypes = [ctypes.c_void_p]
    lib.cuDestroyExternalMemory.restype = ctypes.c_int
    lib.cuExternalMemoryGetMappedBuffer.argtypes = [
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.c_void_p,
        ctypes.POINTER(_CUDA_EXTERNAL_MEMORY_BUFFER_DESC),
    ]
    lib.cuExternalMemoryGetMappedBuffer.restype = ctypes.c_int
    lib.cuMemFree = getattr(lib, "cuMemFree_v2", lib.cuMemFree)
    lib.cuMemFree.argtypes = [ctypes.c_ulonglong]
    lib.cuMemFree.restype = ctypes.c_int
    lib.cuImportExternalSemaphore.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC),
    ]
    lib.cuImportExternalSemaphore.restype = ctypes.c_int
    lib.cuDestroyExternalSemaphore.argtypes = [ctypes.c_void_p]
    lib.cuDestroyExternalSemaphore.restype = ctypes.c_int
    lib.cuWaitExternalSemaphoresAsync.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_CUDA_EXTERNAL_SEMAPHORE_PARAMS),
        ctypes.c_uint,
        ctypes.c_void_p,
    ]
    lib.cuWaitExternalSemaphoresAsync.restype = ctypes.c_int
    lib.cuSignalExternalSemaphoresAsync.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_CUDA_EXTERNAL_SEMAPHORE_PARAMS),
        ctypes.c_uint,
        ctypes.c_void_p,
    ]
    lib.cuSignalExternalSemaphoresAsync.restype = ctypes.c_int
    lib.cuMemcpyDtoDAsync = getattr(lib, "cuMemcpyDtoDAsync_v2", lib.cuMemcpyDtoDAsync)
    lib.cuMemcpyDtoDAsync.argtypes = [
        ctypes.c_ulonglong,
        ctypes.c_ulonglong,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.cuMemcpyDtoDAsync.restype = ctypes.c_int
    lib.cuMemcpyDtoHAsync = getattr(lib, "cuMemcpyDtoHAsync_v2", lib.cuMemcpyDtoHAsync)
    lib.cuMemcpyDtoHAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulonglong,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.cuMemcpyDtoHAsync.restype = ctypes.c_int
    lib.cuMemcpyHtoDAsync = getattr(lib, "cuMemcpyHtoDAsync_v2", lib.cuMemcpyHtoDAsync)
    lib.cuMemcpyHtoDAsync.argtypes = [
        ctypes.c_ulonglong,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.cuMemcpyHtoDAsync.restype = ctypes.c_int
    return lib


def _check_cu(lib, rc: int, what: str) -> None:
    if rc == CUDA_SUCCESS:
        return
    name = ctypes.c_char_p()
    lib.cuGetErrorName(rc, ctypes.byref(name))
    label = name.value.decode("ascii", errors="replace") if name.value else str(rc)
    raise RuntimeError(f"CUDA error in {what}: {label} ({rc})")


def _import_ext_buf(cuda, arr, dev):
    ext_buf = dlpack.export_external_buffer(arr, handle_type="opaque_fd", copy=False)
    fd = -1
    ext_mem = ctypes.c_void_p()
    dptr = ctypes.c_ulonglong(0)
    try:
        fd = os.dup(ext_buf.fd)
        mem_desc = _CUDA_EXTERNAL_MEMORY_HANDLE_DESC()
        mem_desc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD
        mem_desc.handle.fd = fd
        mem_desc.size = ext_buf.allocation_size
        mem_desc.flags = CUDA_EXTERNAL_MEMORY_DEDICATED if ext_buf.dedicated_allocation else 0
        _check_cu(cuda, cuda.cuImportExternalMemory(ctypes.byref(ext_mem), ctypes.byref(mem_desc)), "cuImportExternalMemory")
        fd = -1  # CUDA owns the fd on success.
        buf_desc = _CUDA_EXTERNAL_MEMORY_BUFFER_DESC()
        buf_desc.offset = 0
        buf_desc.size = ext_buf.size
        buf_desc.flags = 0
        _check_cu(
            cuda,
            cuda.cuExternalMemoryGetMappedBuffer(ctypes.byref(dptr), ext_mem, ctypes.byref(buf_desc)),
            "cuExternalMemoryGetMappedBuffer",
        )
        return ext_mem, dptr, ext_buf.size, ext_buf.allocation_size, ext_buf.dedicated_allocation
    except Exception:
        if fd >= 0:
            os.close(fd)
        if dptr.value:
            cuda.cuMemFree(dptr.value)
        if ext_mem.value:
            cuda.cuDestroyExternalMemory(ext_mem)
        raise
    finally:
        ext_buf.close()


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


def _compile_gl_program(egl):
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

    def _build(stage: int, src: bytes) -> int:
        sh = gl_create_shader(stage)
        gl_shader_source(sh, 1, (ctypes.c_char_p * 1)(src), None)
        gl_compile_shader(sh)
        ok = ctypes.c_int(0)
        gl_get_shader_iv(sh, GL_COMPILE_STATUS, ctypes.byref(ok))
        if not ok.value:
            buf = ctypes.create_string_buffer(2048)
            gl_get_shader_log(sh, 2048, None, buf)
            gl_delete_shader(sh)
            raise RuntimeError(f"GL shader compile failed: {buf.value.decode('utf-8', 'replace')}")
        return sh

    vs = _build(GL_VERTEX_SHADER, VS_SRC)
    fs = _build(GL_FRAGMENT_SHADER, FS_SRC)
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


def _synthetic_image(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h * 0.5, w * 0.5
    r = np.hypot(xx - cx, yy - cy)
    rings = 0.5 + 0.5 * np.cos(r * 0.25)
    checker = (((xx // 16).astype(np.int32) + (yy // 16).astype(np.int32)) & 1).astype(np.float32)
    cross = ((np.abs(xx - cx) < 6.0) | (np.abs(yy - cy) < 6.0)).astype(np.float32)
    return np.clip(0.45 * rings + 0.35 * checker + 0.20 * cross, 0.0, 1.0).astype(np.float32)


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


def _try_render_egl(dev, caps, shared_rgba, w: int, h: int, tl_sem, final_tl_val: int, cu_stream, cuda):
    """Optionally render ``shared_rgba`` via surfaceless EGL/OpenGL 4.5 core.

    Returns ``(status_str, readback_fn)`` where ``readback_fn`` reads back the FBO
    pixels only when called (after ``dev.stats()`` is asserted).
    """
    egl, gl = _load_egl_gl()
    if egl is None or gl is None:
        return "skipped (libEGL.so.1 / libGL.so.1 unavailable)", None, None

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
        return "skipped (no EGL display)", None, None

    maj, min_ = ctypes.c_int(0), ctypes.c_int(0)
    if not egl.eglInitialize(dpy, ctypes.byref(maj), ctypes.byref(min_)):
        return "skipped (eglInitialize failed)", None, None

    ctx = None
    gl_mem = ctypes.c_uint(0)
    gl_pbo = ctypes.c_uint(0)
    gl_src_tex = ctypes.c_uint(0)
    gl_fbo_tex = ctypes.c_uint(0)
    gl_fbo = ctypes.c_uint(0)
    gl_vao = ctypes.c_uint(0)
    gl_prog = 0
    buf_fd = -1
    cleanup = None

    try:
        egl_exts = set((egl.eglQueryString(dpy, EGL_EXTENSIONS) or b"").decode("ascii", "replace").split())
        if not egl.eglBindAPI(EGL_OPENGL_API):
            egl.eglTerminate(dpy)
            return "skipped (eglBindAPI unsupported)", None, None

        cfg_attrs = (ctypes.c_int * 5)(EGL_SURFACE_TYPE, 0, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE)
        cfg = ctypes.c_void_p()
        num_cfg = ctypes.c_int(0)
        if not egl.eglChooseConfig(dpy, cfg_attrs, ctypes.byref(cfg), 1, ctypes.byref(num_cfg)) or num_cfg.value < 1:
            egl.eglTerminate(dpy)
            return "skipped (no surfaceless EGLConfig)", None, None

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
            if ctx:
                egl.eglDestroyContext(dpy, ctx)
            egl.eglTerminate(dpy)
            return "skipped (OpenGL 4.5 core unavailable)", None, None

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

        required_gl = {"GL_EXT_memory_object", "GL_EXT_memory_object_fd"}
        if not required_gl.issubset(gl_exts) or None in (
            gl_get_ubyi,
            gl_create_mem,
            gl_delete_mem,
            gl_mem_param_iv,
            gl_import_mem_fd,
            gl_buf_storage_mem,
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
            egl.eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT)
            egl.eglDestroyContext(dpy, ctx)
            egl.eglTerminate(dpy)
            return f"skipped (GL {renderer!r} lacks EXT_memory_object_fd)", None, None

        num_uuids = ctypes.c_int(0)
        gl.glGetIntegerv(GL_NUM_DEVICE_UUIDS_EXT, ctypes.byref(num_uuids))
        gl_uuids = []
        for i in range(max(0, num_uuids.value)):
            u = (ctypes.c_ubyte * 16)()
            gl_get_ubyi(GL_DEVICE_UUID_EXT, i, u)
            gl_uuids.append(bytes(u))
        if caps.device_uuid not in gl_uuids:
            egl.eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT)
            egl.eglDestroyContext(dpy, ctx)
            egl.eglTerminate(dpy)
            return f"skipped (GL {renderer!r} UUID != Vulkan UUID)", None, None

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

        # Sync CUDA/Vulkan -> EGL/OpenGL GPU-side via SYNC_FD when available.
        sync_label = "stream_sync"
        if caps.semaphore_sync_fd:
            with dlpack.export_semaphore(dev, handle_type="sync_fd") as sync_sem:
                dev.flush_sync(wait_sem=tl_sem, wait_value=final_tl_val, signal_sem=sync_sem, wait=False)
                sync_fd = sync_sem.export_sync_fd()
                if has_native_fence and sync_fd >= 0:
                    attrs = (ctypes.c_int * 3)(EGL_SYNC_NATIVE_FENCE_FD_ANDROID, sync_fd, EGL_NONE)
                    egl_sync = egl_create_sync(dpy, EGL_SYNC_NATIVE_FENCE_ANDROID, attrs)
                    if not egl_sync:
                        os.close(sync_fd)
                        raise RuntimeError("eglCreateSyncKHR(EGL_SYNC_NATIVE_FENCE_ANDROID) failed")
                    try:
                        egl_wait_sync(dpy, egl_sync, 0)
                        sync_label = "sync_fd+egl_native_fence"
                    finally:
                        egl_destroy_sync(dpy, egl_sync)
                elif sync_fd >= 0:
                    try:
                        poller = select.poll()
                        poller.register(sync_fd, select.POLLIN)
                        events = poller.poll(5000)
                        assert events and (events[0][1] & select.POLLIN)
                        sync_label = "sync_fd+poll"
                    finally:
                        os.close(sync_fd)
        else:
            _check_cu(cuda, cuda.cuStreamSynchronize(cu_stream), "cuStreamSynchronize")
            dev.sync()

        gl_prog = _compile_gl_program(egl)
        gl_use_prog(gl_prog)
        gl_uniform1i(gl_get_uniform(gl_prog, b"u_tex"), 0)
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

        gl_active_tex(GL_TEXTURE0)
        gl.glBindTexture(GL_TEXTURE_2D, gl_src_tex)
        gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, gl_pbo)
        gl.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, ctypes.c_void_p(0))
        gl.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

        gl.glViewport(0, 0, w, h)
        gl.glClear(GL_COLOR_BUFFER_BIT)
        gl.glDrawArrays(GL_TRIANGLES, 0, 3)

        def _readback() -> np.ndarray:
            arr = np.empty((h, w, 4), dtype=np.uint8)
            gl_bind_fbo(GL_FRAMEBUFFER, gl_fbo)
            gl.glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, arr.ctypes.data_as(ctypes.c_void_p))
            gl.glFinish()
            return arr

        def _cleanup() -> None:
            if gl_pbo.value:
                gl.glDeleteBuffers(1, ctypes.byref(gl_pbo))
            if gl_src_tex.value:
                gl.glDeleteTextures(1, ctypes.byref(gl_src_tex))
            if gl_fbo_tex.value:
                gl.glDeleteTextures(1, ctypes.byref(gl_fbo_tex))
            if gl_fbo.value:
                gl_delete_fbo(1, ctypes.byref(gl_fbo))
            if gl_vao.value:
                gl_delete_vao(1, ctypes.byref(gl_vao))
            if gl_prog:
                gl_delete_prog(gl_prog)
            if gl_mem.value:
                gl_delete_mem(1, ctypes.byref(gl_mem))
            gl.glFinish()
            egl.eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT)
            egl.eglDestroyContext(dpy, ctx)
            egl.eglTerminate(dpy)

        cleanup = _cleanup
        return f"rendered ({renderer}, {sync_label})", _readback, cleanup
    except Exception:
        if buf_fd >= 0:
            os.close(buf_fd)
        if cleanup is not None:
            cleanup()
        elif ctx:
            gl.glFinish()
            egl.eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT)
            egl.eglDestroyContext(dpy, ctx)
            egl.eglTerminate(dpy)
        else:
            egl.eglTerminate(dpy)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="4-stage zero-copy Vulkan compute -> CUDA/PyTorch/CuPy -> EGL demo")
    parser.add_argument("--size", type=int, default=256, help="Square image width/height (default: 256)")
    parser.add_argument("--save", type=str, default=None, help="Optional output PNG path")
    args = parser.parse_args()

    h = w = int(args.size)
    cuda = _load_cuda()
    if cuda is None:
        print("[skip] libcuda.so.1 not available")
        return 0
    if cuda.cuInit(0) != CUDA_SUCCESS:
        print("[skip] cuInit(0) failed (no usable NVIDIA CUDA driver)")
        return 0
    cu_count = ctypes.c_int(0)
    if cuda.cuDeviceGetCount(ctypes.byref(cu_count)) != CUDA_SUCCESS or cu_count.value < 1:
        print("[skip] no CUDA devices found")
        return 0

    cu_dev = None
    cu_ctx = ctypes.c_void_p()
    cu_stream = ctypes.c_void_p()
    cu_ext_sem = ctypes.c_void_p()
    ext_mems: list[ctypes.c_void_p] = []
    cu_dptrs: list[ctypes.c_ulonglong] = []
    sem_fd = -1
    egl_cleanup = None

    with pahoe.Device(0) as dev:
        caps = dlpack.capabilities(dev)
        if not (caps.opaque_fd_buffer and caps.semaphore_opaque_fd and caps.timeline_semaphore):
            print(
                f"[skip] device {dev.name!r} lacks OPAQUE_FD buffer/timeline semaphore interop "
                f"(buf={caps.supported_buffer_handles}, sem={caps.supported_semaphore_handles})"
            )
            return 0

        for idx in range(cu_count.value):
            cand = ctypes.c_int(0)
            uuid = _CUuuid()
            if (
                cuda.cuDeviceGet(ctypes.byref(cand), idx) == CUDA_SUCCESS
                and cuda.cuDeviceGetUuid(ctypes.byref(uuid), cand.value) == CUDA_SUCCESS
                and bytes(uuid.bytes) == caps.device_uuid
            ):
                cu_dev = cand.value
                break
        if cu_dev is None:
            print(f"[skip] no CUDA device matches Vulkan deviceUUID for {dev.name!r}")
            return 0

        print(f"[info] matched Vulkan {dev.name!r} <-> CUDA device {cu_dev} by 16-byte deviceUUID")

        try:
            _check_cu(cuda, cuda.cuDevicePrimaryCtxRetain(ctypes.byref(cu_ctx), cu_dev), "cuDevicePrimaryCtxRetain")
            _check_cu(cuda, cuda.cuCtxSetCurrent(cu_ctx), "cuCtxSetCurrent")
            _check_cu(cuda, cuda.cuStreamCreate(ctypes.byref(cu_stream), CU_STREAM_NON_BLOCKING), "cuStreamCreate")

            # One-time setup uploads & shader compilation before reset_stats().
            img_np = _synthetic_image(h, w)
            coords = np.arange(-4, 5, dtype=np.float32)
            gauss = np.exp(-(coords[:, None] ** 2 + coords[None, :] ** 2) / (2.0 * 1.6**2))
            gauss = (gauss / gauss.sum()).astype(np.float32)
            sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
            sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

            img_gpu = pahoe.asarray(img_np, device=dev)
            g_spec = pahoe.fft.rfft2(pahoe.asarray(_build_kernel_padded(gauss, h, w), device=dev))
            sx_spec = pahoe.fft.rfft2(pahoe.asarray(_build_kernel_padded(sobel_x, h, w), device=dev))
            sy_spec = pahoe.fft.rfft2(pahoe.asarray(_build_kernel_padded(sobel_y, h, w), device=dev))

            shared_feat = dlpack.empty_shareable((2, h, w), np.float32, device=dev, handle_type="opaque_fd")
            shared_rgba = dlpack.empty_shareable((h, w), np.uint32, device=dev, handle_type="opaque_fd")
            write_feat = pahoe.compile_kernel(WRITE_FEAT_SHADER, device=dev)
            pack_rgba_feat = pahoe.compile_kernel(PACK_RGBA_FROM_FEAT_SHADER, device=dev)

            feat_mem, feat_dptr, feat_nbytes, feat_alloc, feat_ded = _import_ext_buf(cuda, shared_feat, dev)
            ext_mems.append(feat_mem)
            cu_dptrs.append(feat_dptr)
            rgba_mem, rgba_dptr, rgba_nbytes, rgba_alloc, rgba_ded = _import_ext_buf(cuda, shared_rgba, dev)
            ext_mems.append(rgba_mem)
            cu_dptrs.append(rgba_dptr)
            print(
                f"[ok] CUDA imported shared_feat (CUdeviceptr=0x{feat_dptr.value:x}, alloc={feat_alloc}, "
                f"ded={feat_ded}) and shared_rgba (CUdeviceptr=0x{rgba_dptr.value:x}, alloc={rgba_alloc}, "
                f"ded={rgba_ded})"
            )

            # Optional PyTorch / CuPy detection (strictly lazy).
            torch_mod = None
            cupy_mod = None
            try:
                import torch as _torch

                if _torch.cuda.is_available():
                    torch_mod = _torch
            except Exception:
                pass
            if torch_mod is None:
                try:
                    import cupy as _cupy

                    cupy_mod = _cupy
                except Exception:
                    pass

            shared_feat_cu = None
            feat_cu_dptr = ctypes.c_ulonglong(0)
            if torch_mod is None and cupy_mod is None:
                shared_feat_cu = dlpack.empty_shareable((2, h, w), np.float32, device=dev, handle_type="opaque_fd")
                feat_cu_mem, feat_cu_dptr, _, _, _ = _import_ext_buf(cuda, shared_feat_cu, dev)
                ext_mems.append(feat_cu_mem)
                cu_dptrs.append(feat_cu_dptr)

            # Warm up FFT twiddle & Slang kernel caches before dev.reset_stats().
            _ws = pahoe.fft.rfft2(img_gpu)
            _wb = pahoe.fft.irfft2(_ws * g_spec, s=(h, w))
            _wbs = pahoe.fft.rfft2(_wb)
            _wgx = pahoe.fft.irfft2(_wbs * sx_spec, s=(h, w))
            _we = pahoe.sqrt(_wgx * _wgx)
            write_feat(blur=_wb, edges=_we, feat=shared_feat, n=h * w)
            if shared_feat_cu is not None:
                pack_rgba_feat(feat=shared_feat_cu, rgba=shared_rgba, edge_gain=EDGE_GAIN, blur_mix=BLUR_MIX)
            dev.sync()

            with dlpack.export_semaphore(dev, timeline=True, initial_value=0, handle_type="opaque_fd") as tl_sem:
                sem_fd = os.dup(tl_sem.fd)
                sem_desc = _CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC()
                sem_desc.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD
                sem_desc.handle.fd = sem_fd
                sem_desc.flags = 0
                _check_cu(
                    cuda,
                    cuda.cuImportExternalSemaphore(ctypes.byref(cu_ext_sem), ctypes.byref(sem_desc)),
                    "cuImportExternalSemaphore",
                )
                sem_fd = -1  # CUDA owns the fd on success.

                # ---- Zero-copy measurement window starts here ----
                dev.reset_stats()

                # Stage 1 (Vulkan): 2D FFT blur + Sobel edges -> shared_feat, signal timeline=1.
                img_spec = pahoe.fft.rfft2(img_gpu)
                blur = pahoe.fft.irfft2(img_spec * g_spec, s=(h, w))
                b_spec = pahoe.fft.rfft2(blur)
                gx = pahoe.fft.irfft2(b_spec * sx_spec, s=(h, w))
                gy = pahoe.fft.irfft2(b_spec * sy_spec, s=(h, w))
                edges = pahoe.sqrt(gx * gx + gy * gy)
                write_feat(blur=blur, edges=edges, feat=shared_feat, n=h * w)
                dev.flush_sync(signal_sem=tl_sem, signal_value=1, wait=False)

                # Stage 2 (CUDA): wait on timeline=1 on non-blocking CUstream.
                wait_p = _CUDA_EXTERNAL_SEMAPHORE_PARAMS()
                wait_p.params.fence.value = 1
                _check_cu(
                    cuda,
                    cuda.cuWaitExternalSemaphoresAsync(
                        ctypes.byref(cu_ext_sem), ctypes.byref(wait_p), 1, cu_stream
                    ),
                    "cuWaitExternalSemaphoresAsync(1)",
                )

                feat_view = _CudaArrayView(feat_dptr.value, (2, h, w), np.dtype(np.float32))
                rgba_view_i32 = _CudaArrayView(rgba_dptr.value, (h, w), np.dtype(np.int32))
                sig_p = _CUDA_EXTERNAL_SEMAPHORE_PARAMS()
                sig_p.params.fence.value = 2
                final_tl = 2

                if torch_mod is not None:
                    ext_stream = torch_mod.cuda.ExternalStream(int(cu_stream.value))
                    with torch_mod.cuda.stream(ext_stream):
                        feat_t = torch_mod.as_tensor(feat_view, device="cuda")
                        rgba_t = torch_mod.as_tensor(rgba_view_i32, device="cuda")
                        assert feat_t.data_ptr() == feat_dptr.value, "PyTorch copied shared_feat!"
                        assert rgba_t.data_ptr() == rgba_dptr.value, "PyTorch copied shared_rgba!"
                        b = feat_t[0].clamp(0.0, 1.0)
                        e = (feat_t[1] * EDGE_GAIN).clamp(0.0, 1.0)
                        r = (b * BLUR_MIX + e * 0.95).clamp(0.0, 1.0)
                        g = (b * (BLUR_MIX * 0.85) + e * 0.55).clamp(0.0, 1.0)
                        bl = (b * (0.25 + 0.65 * BLUR_MIX) + e * 0.15).clamp(0.0, 1.0)
                        ur = (r * 255.0 + 0.5).to(torch_mod.int32)
                        ug = (g * 255.0 + 0.5).to(torch_mod.int32)
                        ub = (bl * 255.0 + 0.5).to(torch_mod.int32)
                        rgba_t.copy_(ur | (ug << 8) | (ub << 16) | (-16777216))
                    _check_cu(
                        cuda,
                        cuda.cuSignalExternalSemaphoresAsync(
                            ctypes.byref(cu_ext_sem), ctypes.byref(sig_p), 1, cu_stream
                        ),
                        "cuSignalExternalSemaphoresAsync(2)",
                    )
                    cuda_mode = "pytorch_zero_copy"
                elif cupy_mod is not None:
                    ext_stream = cupy_mod.cuda.ExternalStream(int(cu_stream.value))
                    with ext_stream:
                        feat_mem_cp = cupy_mod.cuda.UnownedMemory(feat_dptr.value, feat_nbytes, shared_feat)
                        rgba_mem_cp = cupy_mod.cuda.UnownedMemory(rgba_dptr.value, rgba_nbytes, shared_rgba)
                        feat_cp = cupy_mod.ndarray((2, h, w), np.float32, cupy_mod.cuda.MemoryPointer(feat_mem_cp, 0))
                        rgba_cp = cupy_mod.ndarray((h, w), np.uint32, cupy_mod.cuda.MemoryPointer(rgba_mem_cp, 0))
                        b = cupy_mod.clip(feat_cp[0], 0.0, 1.0)
                        e = cupy_mod.clip(feat_cp[1] * EDGE_GAIN, 0.0, 1.0)
                        r = cupy_mod.clip(b * BLUR_MIX + e * 0.95, 0.0, 1.0)
                        g = cupy_mod.clip(b * (BLUR_MIX * 0.85) + e * 0.55, 0.0, 1.0)
                        bl = cupy_mod.clip(b * (0.25 + 0.65 * BLUR_MIX) + e * 0.15, 0.0, 1.0)
                        ur = (r * 255.0 + 0.5).astype(cupy_mod.uint32)
                        ug = (g * 255.0 + 0.5).astype(cupy_mod.uint32)
                        ub = (bl * 255.0 + 0.5).astype(cupy_mod.uint32)
                        rgba_cp[...] = ur | (ug << 8) | (ub << 16) | cupy_mod.uint32(0xFF000000)
                    _check_cu(
                        cuda,
                        cuda.cuSignalExternalSemaphoresAsync(
                            ctypes.byref(cu_ext_sem), ctypes.byref(sig_p), 1, cu_stream
                        ),
                        "cuSignalExternalSemaphoresAsync(2)",
                    )
                    cuda_mode = "cupy_zero_copy"
                else:
                    assert feat_view.__cuda_array_interface__["data"][0] == feat_dptr.value
                    assert rgba_view_i32.__cuda_array_interface__["data"][0] == rgba_dptr.value
                    _check_cu(
                        cuda,
                        cuda.cuMemcpyDtoDAsync(feat_cu_dptr.value, feat_dptr.value, feat_nbytes, cu_stream),
                        "cuMemcpyDtoDAsync",
                    )
                    _check_cu(
                        cuda,
                        cuda.cuSignalExternalSemaphoresAsync(
                            ctypes.byref(cu_ext_sem), ctypes.byref(sig_p), 1, cu_stream
                        ),
                        "cuSignalExternalSemaphoresAsync(2)",
                    )
                    pack_rgba_feat(feat=shared_feat_cu, rgba=shared_rgba, edge_gain=EDGE_GAIN, blur_mix=BLUR_MIX)
                    dev.flush_sync(
                        wait_sem=tl_sem, wait_value=2, signal_sem=tl_sem, signal_value=3, wait=False
                    )
                    final_tl = 3
                    cuda_mode = "cuda_driver_d2d"

                # Stage 3 (Optional EGL/OpenGL 4.5 texture render when matching UUID exists).
                egl_status, egl_readback, egl_cleanup = _try_render_egl(
                    dev, caps, shared_rgba, w, h, tl_sem, final_tl, cu_stream, cuda
                )

                # Snapshot Device.stats() BEFORE any verification readback!
                st = dev.stats()
                print(
                    f"[ok] pipeline ({cuda_mode}, egl={egl_status}): "
                    f"dispatches={st.dispatches}, uploads={st.uploads} ({st.upload_bytes} B), "
                    f"downloads={st.downloads} ({st.download_bytes} B)"
                )
                assert st.dispatches > 0
                assert st.uploads == 0 and st.upload_bytes == 0, f"Unexpected host uploads: {st}"
                assert st.downloads == 0 and st.download_bytes == 0, f"Unexpected host downloads: {st}"

                _check_cu(cuda, cuda.cuStreamSynchronize(cu_stream), "cuStreamSynchronize")
                dev.sync()

                # Verification readback (outside the zero-copy pipeline window).
                if egl_readback is not None:
                    got_rgba = egl_readback()
                    source_label = "GL FBO"
                else:
                    got_rgba = shared_rgba.to_numpy().view(np.uint8).reshape(h, w, 4)
                    source_label = "shared_rgba"

            ref_spec = np.fft.rfft2(img_np)
            ref_blur = np.fft.irfft2(ref_spec * np.fft.rfft2(_build_kernel_padded(gauss, h, w)), s=(h, w))
            ref_bs = np.fft.rfft2(ref_blur)
            ref_gx = np.fft.irfft2(ref_bs * np.fft.rfft2(_build_kernel_padded(sobel_x, h, w)), s=(h, w))
            ref_gy = np.fft.irfft2(ref_bs * np.fft.rfft2(_build_kernel_padded(sobel_y, h, w)), s=(h, w))
            ref_rgba = _pack_rgba_cpu(ref_blur, np.sqrt(ref_gx * ref_gx + ref_gy * ref_gy), EDGE_GAIN, BLUR_MIX)
            max_err = int(np.max(np.abs(got_rgba.astype(np.int32) - ref_rgba.astype(np.int32))))
            assert max_err <= 2, f"{source_label} differed from NumPy FFT reference: max_err={max_err}"
            print(f"[ok] {source_label} verified vs NumPy FFT reference (max_abs_err={max_err} / 255 LSB)")

            if args.save:
                from PIL import Image

                Image.fromarray(got_rgba, mode="RGBA").save(args.save)
                print(f"[ok] saved frame to {args.save}")
        finally:
            if egl_cleanup is not None:
                egl_cleanup()
            if sem_fd >= 0:
                os.close(sem_fd)
            if cu_ext_sem.value:
                cuda.cuDestroyExternalSemaphore(cu_ext_sem)
            for dptr in cu_dptrs:
                if dptr.value:
                    cuda.cuMemFree(dptr.value)
            for em in ext_mems:
                if em.value:
                    cuda.cuDestroyExternalMemory(em)
            if cu_stream.value:
                cuda.cuStreamDestroy(cu_stream)
            if cu_ctx.value:
                cuda.cuDevicePrimaryCtxRelease(cu_dev)

    print("zero_copy_pipeline_cuda_egl.py OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
