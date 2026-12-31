"""cuFFT/VkFFT-style Vulkan + Slang GPU FFT engine (f32/c64 + capability-gated f64/c128).

Implements:
- Tier 1: single-pass fused shared-memory mixed-radix (2/3/4/5) Stockham FFT (N <= 1024 f32, N <= 512 f64)
- Tier 2: Four-Step Cooley-Tukey with bank-conflict-free 16x16 tiled transpose + global Stockham fallback
- Tier 3: native even-N half-size RFFT/IRFFT (zero-copy float<->complex buffer reinterpret)
- Tier 4: Bluestein chirp-z for arbitrary prime / non-5-smooth lengths with LRU-cached chirps
- Full NumPy-compatible API (fft/ifft/fft2/ifft2/fftn/ifftn/rfft/irfft/hfft/ihfft/shift/freq)
- SciPy uarray backend (``scipy_backend()``), DCT/DST Types 1-4, ``fftconvolve``, and STFT/ISTFT
"""

from __future__ import annotations

import builtins
import collections
import math
import struct
import types
import weakref
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import array as _arr
from .array import (
    Array,
    _alloc_out,
    _as_gpu,
    _is_complex_dtype,
    _normalize_axis,
    _prod,
    _require_float64,
    asarray,
    complex64,
    complex128,
    default_device,
    float32,
    float64,
)
from .runtime import Buffer, Device

# ---------------------------------------------------------------------------
# 5-smooth factorization, Four-Step splitting & Bluestein LRU cache
# ---------------------------------------------------------------------------

_BLUESTEIN_CACHE_MAX = 64
# Key: (dev_ptr, n, m, inverse, is_f64) -> (weakref(dev), w_buf, b_hat_buf)
_BLUESTEIN_CACHE: "collections.OrderedDict[Tuple[int, int, int, bool, bool], Tuple[weakref.ReferenceType[Device], Buffer, Buffer]]" = collections.OrderedDict()


def _clear_fft_cache() -> None:
    _BLUESTEIN_CACHE.clear()


def next_fast_len(target: int, real: bool = False) -> int:
    """Return the smallest 5-smooth length ``>= target`` (factorizable into 2, 3, 5)."""
    n = int(target)
    if n < 0:
        raise ValueError(f"target must be non-negative (got {n})")
    if n <= 1:
        return n
    while True:
        tmp = n
        for p in (2, 3, 5):
            while tmp % p == 0:
                tmp //= p
        if tmp == 1:
            return n
        n += 1


def _factor_radices(n: int) -> Optional[List[int]]:
    if n <= 0:
        return None
    if n == 1:
        return []
    radices: List[int] = []
    tmp = n
    while tmp % 4 == 0:
        radices.append(4)
        tmp //= 4
    while tmp % 5 == 0:
        radices.append(5)
        tmp //= 5
    while tmp % 3 == 0:
        radices.append(3)
        tmp //= 3
    while tmp % 2 == 0:
        radices.append(2)
        tmp //= 2
    return radices if tmp == 1 else None


def _pack_radices(radices: Sequence[int]) -> Tuple[int, int]:
    lo = 0
    hi = 0
    for idx, r in enumerate(radices):
        if idx < 8:
            lo |= (r & 0xF) << (idx * 4)
        else:
            hi |= (r & 0xF) << ((idx - 8) * 4)
    return lo, hi


def _is_5smooth(n: int) -> bool:
    return _factor_radices(n) is not None


def _split_four_step(n: int, max_side: int) -> Optional[Tuple[int, int]]:
    if n > max_side * max_side:
        return None
    # Collect all divisors of n up to max_side via prime powers
    exps = {2: 0, 3: 0, 5: 0}
    tmp = n
    for p in (2, 3, 5):
        while tmp % p == 0:
            exps[p] += 1
            tmp //= p
    if tmp != 1:
        return None
    best: Optional[Tuple[int, int]] = None
    best_diff = n + 1
    p2 = 1
    for _ in range(exps[2] + 1):
        p3 = p2
        for _ in range(exps[3] + 1):
            p5 = p3
            for _ in range(exps[5] + 1):
                if p5 <= max_side:
                    other = n // p5
                    if other <= max_side:
                        diff = abs(p5 - other)
                        if diff < best_diff:
                            best_diff = diff
                            best = (p5, other)
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return best


def _norm_scale(n: int, inverse: bool, norm: Optional[str]) -> float:
    if n <= 0:
        return 1.0
    if norm is None or norm == "backward":
        return (1.0 / n) if inverse else 1.0
    if norm == "ortho":
        return 1.0 / math.sqrt(n)
    if norm == "forward":
        return 1.0 if inverse else (1.0 / n)
    raise ValueError(f"Invalid norm value {norm!r}; expected None, 'backward', 'ortho', or 'forward'")


def _pack_f32_pc(
    p0: int = 0,
    p1: int = 0,
    p2: int = 0,
    p3: int = 0,
    p4: int = 0,
    p5: int = 0,
    p6: int = 0,
    p7: int = 0,
    f0: float = 0.0,
    f1: float = 0.0,
    f2: float = 0.0,
    f3: float = 0.0,
    i0: int = 0,
    i1: int = 0,
    i2: int = 0,
    i3: int = 0,
) -> bytes:
    return struct.pack(
        "<8I4f4i",
        p0, p1, p2, p3, p4, p5, p6, p7,
        float(f0), float(f1), float(f2), float(f3),
        int(i0), int(i1), int(i2), int(i3),
    )


def _pack_f64_pc(
    p0: int = 0,
    p1: int = 0,
    p2: int = 0,
    p3: int = 0,
    p4: int = 0,
    p5: int = 0,
    p6: int = 0,
    p7: int = 0,
    d0: float = 0.0,
    d1: float = 0.0,
    i0: int = 0,
    i1: int = 0,
    i2: int = 0,
    i3: int = 0,
) -> bytes:
    return struct.pack(
        "<8I2d4i",
        p0, p1, p2, p3, p4, p5, p6, p7,
        float(d0), float(d1),
        int(i0), int(i1), int(i2), int(i3),
    )


def _k32(dev: Device, entry: str):
    return dev.cached_kernel("fft/fft_f32.slang", entry=entry, num_buffers=3, push_bytes=64)


def _k64(dev: Device, entry: str):
    return dev.cached_kernel("fft/fft_f64.slang", entry=entry, num_buffers=3, push_bytes=64)


def _k64r(dev: Device, entry: str):
    return dev.cached_kernel("fft/fft_f64_real.slang", entry=entry, num_buffers=4, push_bytes=16)


def _dispatch_transpose(
    dev: Device,
    in_buf: Buffer,
    out_buf: Buffer,
    batch: int,
    h: int,
    w: int,
    *,
    is_f64: bool,
    apply_twiddle: bool = False,
    direction: float = -1.0,
) -> None:
    if batch * h * w <= 0:
        return
    gx = (w + 15) // 16
    gy = (h + 15) // 16
    if is_f64:
        _k64(dev, "fft_transpose_tiled_f64").dispatch(
            [in_buf, in_buf, out_buf],
            (gx, gy, batch),
            push=_pack_f64_pc(batch, h, w, 1 if apply_twiddle else 0, d0=direction),
        )
    else:
        _k32(dev, "fft_transpose_tiled").dispatch(
            [in_buf, in_buf, out_buf],
            (gx, gy, batch),
            push=_pack_f32_pc(batch, h, w, 1 if apply_twiddle else 0, f0=direction),
        )


def _get_bluestein_tables(
    dev: Device, n: int, m: int, inverse: bool, is_f64: bool
) -> Tuple[Buffer, Buffer]:
    key = (dev._ptr, n, m, inverse, is_f64)
    hit = _BLUESTEIN_CACHE.get(key)
    if hit is not None:
        dref, w_buf, bhat_buf = hit
        if dref() is dev and w_buf._ptr and bhat_buf._ptr:
            _BLUESTEIN_CACHE.move_to_end(key)
            return w_buf, bhat_buf
        del _BLUESTEIN_CACHE[key]

    direction = 1.0 if inverse else -1.0
    k = np.arange(n, dtype=np.int64)
    mod_idx = (k * k) % (2 * n)
    angles = direction * math.pi * mod_idx.astype(np.float64) / float(n)
    w_np = np.exp(1j * angles)
    b_np = np.zeros(m, dtype=np.complex128)
    b_np[0] = 1.0
    if n > 1:
        wc = np.conj(w_np[1:])
        b_np[1:n] = wc
        b_np[m - n + 1 :] = wc[::-1]
    bhat_np = np.fft.fft(b_np)

    cdtype = np.complex128 if is_f64 else np.complex64
    w_buf = dev.from_numpy(np.ascontiguousarray(w_np.astype(cdtype)))
    bhat_buf = dev.from_numpy(np.ascontiguousarray(bhat_np.astype(cdtype)))

    _BLUESTEIN_CACHE[key] = (weakref.ref(dev), w_buf, bhat_buf)
    while len(_BLUESTEIN_CACHE) > _BLUESTEIN_CACHE_MAX:
        _BLUESTEIN_CACHE.popitem(last=False)
    return w_buf, bhat_buf


def _fft_buf_last(
    dev: Device,
    in_buf: Buffer,
    out_buf: Buffer,
    batch: int,
    n: int,
    inverse: bool,
    scale: float,
    is_f64: bool,
) -> None:
    """Compute batched 1D complex FFT along the contiguous last axis into ``out_buf``."""
    total = batch * n
    if total <= 0:
        return
    if is_f64:
        _require_float64(dev, "complex128 FFT")
    direction = 1.0 if inverse else -1.0
    cdtype = np.complex128 if is_f64 else np.complex64
    radices = _factor_radices(n)

    # Tier 1: single-pass fused shared memory mixed-radix Stockham
    if radices is not None:
        max_shared = 512 if is_f64 else 1024
        if n <= max_shared:
            lo, hi = _pack_radices(radices)
            if is_f64:
                _k64(dev, "fft_shared_512_f64").dispatch(
                    [in_buf, in_buf, out_buf],
                    (batch, 1, 1),
                    push=_pack_f64_pc(batch, n, len(radices), lo, hi, d0=direction, d1=scale),
                )
            else:
                entry = "fft_shared_256" if n <= 256 else "fft_shared_1024"
                _k32(dev, entry).dispatch(
                    [in_buf, in_buf, out_buf],
                    (batch, 1, 1),
                    push=_pack_f32_pc(batch, n, len(radices), lo, hi, f0=direction, f1=scale),
                )
            return

        # Tier 2: Four-Step Cooley-Tukey with bank-conflict-free 16x16 tiled transposes
        split = _split_four_step(n, max_shared)
        if split is not None:
            n1, n2 = split
            tmp1 = dev.buffer((total,), cdtype)
            tmp2 = dev.buffer((total,), cdtype)
            _dispatch_transpose(dev, in_buf, tmp1, batch, n1, n2, is_f64=is_f64)
            _fft_buf_last(dev, tmp1, tmp2, batch * n2, n1, inverse, 1.0, is_f64)
            _dispatch_transpose(dev, tmp2, tmp1, batch, n2, n1, is_f64=is_f64, apply_twiddle=True, direction=direction)
            _fft_buf_last(dev, tmp1, tmp2, batch * n1, n2, inverse, scale, is_f64)
            _dispatch_transpose(dev, tmp2, out_buf, batch, n1, n2, is_f64=is_f64)
            return

        # Tier 2b: global Stockham ping-pong for arbitrarily large 5-smooth lengths
        n_stages = len(radices)
        cur_in = in_buf
        tmp_a = dev.buffer((total,), cdtype) if n_stages > 1 else out_buf
        tmp_b = dev.buffer((total,), cdtype) if n_stages > 2 else out_buf
        m = 1
        stage_kern = _k64(dev, "fft_stockham_stage_f64") if is_f64 else _k32(dev, "fft_stockham_stage")
        for s_idx, r in enumerate(radices):
            is_last = s_idx == n_stages - 1
            cur_out = out_buf if is_last else (tmp_a if s_idx % 2 == 0 else tmp_b)
            s_scale = scale if is_last else 1.0
            n_bf = batch * (n // r)
            push = (
                _pack_f64_pc(batch, n, m, r, d0=direction, d1=s_scale)
                if is_f64
                else _pack_f32_pc(batch, n, m, r, f0=direction, f1=s_scale)
            )
            stage_kern.dispatch([cur_in, cur_in, cur_out], ((n_bf + 255) // 256, 1, 1), push=push)
            cur_in = cur_out
            m *= r
        return

    # Tier 4: Bluestein chirp-z for prime / non-5-smooth lengths
    m = next_fast_len(2 * n - 1)
    w_buf, bhat_buf = _get_bluestein_tables(dev, n, m, inverse, is_f64)
    tmp1 = dev.buffer((batch * m,), cdtype)
    tmp2 = dev.buffer((batch * m,), cdtype)
    if is_f64:
        _k64(dev, "bluestein_pre_f64").dispatch(
            [in_buf, w_buf, tmp1],
            ((batch * m + 255) // 256, 1, 1),
            push=_pack_f64_pc(batch, n, m),
        )
        _fft_buf_last(dev, tmp1, tmp2, batch, m, False, 1.0, True)
        _k64(dev, "c128_pointwise_mul").dispatch(
            [tmp2, bhat_buf, tmp1],
            ((batch * m + 255) // 256, 1, 1),
            push=_pack_f64_pc(batch, m, 1),
        )
        _fft_buf_last(dev, tmp1, tmp2, batch, m, True, 1.0 / m, True)
        _k64(dev, "bluestein_post_f64").dispatch(
            [tmp2, w_buf, out_buf],
            ((total + 255) // 256, 1, 1),
            push=_pack_f64_pc(batch, n, m, d1=scale),
        )
    else:
        _k32(dev, "bluestein_pre").dispatch(
            [in_buf, w_buf, tmp1],
            ((batch * m + 255) // 256, 1, 1),
            push=_pack_f32_pc(batch, n, m),
        )
        _fft_buf_last(dev, tmp1, tmp2, batch, m, False, 1.0, False)
        _k32(dev, "c64_pointwise_mul").dispatch(
            [tmp2, bhat_buf, tmp1],
            ((batch * m + 255) // 256, 1, 1),
            push=_pack_f32_pc(batch, m, 1),
        )
        _fft_buf_last(dev, tmp1, tmp2, batch, m, True, 1.0 / m, False)
        _k32(dev, "bluestein_post").dispatch(
            [tmp2, w_buf, out_buf],
            ((total + 255) // 256, 1, 1),
            push=_pack_f32_pc(batch, n, m, f1=scale),
        )


def _pad_or_crop_last_buf(
    dev: Device, in_buf: Buffer, batch: int, src_n: int, dst_n: int, *, mode: int, is_f64: bool
) -> Buffer:
    """mode: 0 c->c, 1 r->c, 2 r->r."""
    total = batch * dst_n
    if is_f64:
        if mode == 0:
            out = dev.buffer((max(1, total),), np.complex128)
            if total > 0:
                _k64(dev, "fft_pad_crop_c128").dispatch(
                    [in_buf, in_buf, out],
                    ((total + 255) // 256, 1, 1),
                    push=_pack_f64_pc(batch, src_n, dst_n),
                )
            return out
        if mode == 1:
            out = dev.buffer((max(1, total),), np.complex128)
            if total > 0:
                _k64r(dev, "f64_to_c128").dispatch(
                    [in_buf, out, out, in_buf],
                    ((total + 255) // 256, 1, 1),
                    push=struct.pack("<4I", batch, src_n, dst_n, 0),
                )
            return out
        out = dev.buffer((max(1, total),), np.float64)
        if total > 0:
            _k64r(dev, "f64_pad_crop").dispatch(
                [in_buf, out, out, out],
                ((total + 255) // 256, 1, 1),
                push=struct.pack("<4I", batch, src_n, dst_n, 0),
            )
        return out
    dt = np.float32 if mode == 2 else np.complex64
    out = dev.buffer((max(1, total),), dt)
    if total > 0:
        _k32(dev, "fft_pad_crop").dispatch(
            [in_buf, in_buf, out],
            ((total + 255) // 256, 1, 1),
            push=_pack_f32_pc(batch, src_n, dst_n, mode),
        )
    return out


def _ensure_complex_array(x: Any) -> Tuple[Array, bool]:
    arr = _as_gpu(x)
    if arr.dtype == complex128:
        _require_float64(arr.device, "complex128 FFT")
        return arr, True
    if arr.dtype == float64:
        _require_float64(arr.device, "float64 FFT")
        return arr.astype(complex128), True
    if arr.dtype == complex64:
        return arr, False
    return arr.astype(complex64), False


def _ensure_real_array(x: Any) -> Tuple[Array, bool]:
    arr = _as_gpu(x)
    if arr.dtype == float64:
        _require_float64(arr.device, "float64 RFFT")
        return arr, True
    if arr.dtype == complex128:
        _require_float64(arr.device, "complex128 RFFT")
        return _arr.real(arr), True
    if arr.dtype == complex64:
        return _arr.real(arr), False
    if arr.dtype == float32:
        return arr, False
    return arr.astype(float32), False


def _to_target_axis_last(x: Array, ax: int) -> Tuple[Array, Tuple[int, ...]]:
    if ax == x.ndim - 1:
        return x, x.shape
    return _arr.moveaxis(x, ax, -1), x.shape


def _from_last_to_axis(x: Array, ax: int) -> Array:
    if ax == x.ndim - 1:
        return x
    return _arr.moveaxis(x, -1, ax)


# ---------------------------------------------------------------------------
# Core 1D / 2D / ND Complex & Real FFT API
# ---------------------------------------------------------------------------

def _c2c_1d(x: Any, n: Optional[int], axis: int, norm: Optional[str], inverse: bool) -> Array:
    arr, is_f64 = _ensure_complex_array(x)
    if arr.ndim == 0:
        raise ValueError("FFT requires >= 1D array")
    ax = _normalize_axis(axis, arr.ndim)
    src_n = arr.shape[ax]
    dst_n = src_n if n is None else int(n)
    if dst_n < 1:
        raise ValueError(f"Invalid number of FFT data points ({dst_n}) specified.")
    scale = _norm_scale(dst_n, inverse, norm)
    dev = arr.device
    cdtype = complex128 if is_f64 else complex64
    outer = _prod(arr.shape[:ax])
    inner = _prod(arr.shape[ax + 1 :])
    batch = outer * inner
    out_shape = arr.shape[:ax] + (dst_n,) + arr.shape[ax + 1 :]
    if batch == 0:
        return Array(_alloc_out(dev, out_shape, cdtype), out_shape, dtype=cdtype)

    if inner == 1:
        arr = arr.contiguous()
        in_buf = arr.buffer if dst_n == src_n else _pad_or_crop_last_buf(dev, arr.buffer, batch, src_n, dst_n, mode=0, is_f64=is_f64)
        out_buf = dev.buffer((batch * dst_n,), cdtype)
        _fft_buf_last(dev, in_buf, out_buf, batch, dst_n, inverse, scale, is_f64)
        return Array(out_buf, out_shape, dtype=cdtype)

    # Coalesced tiled transpose brings axis contiguous without 4D generic gather
    arr = arr.contiguous()
    t_buf = dev.buffer((batch * src_n,), cdtype)
    _dispatch_transpose(dev, arr.buffer, t_buf, outer, src_n, inner, is_f64=is_f64)
    in_buf = t_buf if dst_n == src_n else _pad_or_crop_last_buf(dev, t_buf, batch, src_n, dst_n, mode=0, is_f64=is_f64)
    fft_buf = dev.buffer((batch * dst_n,), cdtype)
    _fft_buf_last(dev, in_buf, fft_buf, batch, dst_n, inverse, scale, is_f64)
    out_buf = dev.buffer((batch * dst_n,), cdtype)
    _dispatch_transpose(dev, fft_buf, out_buf, outer, inner, dst_n, is_f64=is_f64)
    return Array(out_buf, out_shape, dtype=cdtype)


def fft(a: Any, n: Optional[int] = None, axis: int = -1, norm: Optional[str] = None) -> Array:
    """Compute the 1D discrete Fourier transform on GPU."""
    return _c2c_1d(a, n, axis, norm, inverse=False)


def ifft(a: Any, n: Optional[int] = None, axis: int = -1, norm: Optional[str] = None) -> Array:
    """Compute the 1D inverse discrete Fourier transform on GPU."""
    return _c2c_1d(a, n, axis, norm, inverse=True)


def rfft(a: Any, n: Optional[int] = None, axis: int = -1, norm: Optional[str] = None) -> Array:
    """Compute the 1D real-to-complex FFT (native half-size complex FFT for even ``n``)."""
    arr, is_f64 = _ensure_real_array(a)
    if arr.ndim == 0:
        raise ValueError("rfft requires >= 1D array")
    ax = _normalize_axis(axis, arr.ndim)
    work, _ = _to_target_axis_last(arr, ax)
    src_n = work.shape[-1]
    dst_n = src_n if n is None else int(n)
    if dst_n < 1:
        raise ValueError(f"Invalid number of FFT data points ({dst_n}) specified.")
    batch = _prod(work.shape[:-1])
    spec_len = dst_n // 2 + 1
    out_last_shape = work.shape[:-1] + (spec_len,)
    cdtype = complex128 if is_f64 else complex64
    dev = work.device
    if batch == 0:
        out_empty = Array(_alloc_out(dev, out_last_shape, cdtype), out_last_shape, dtype=cdtype)
        return _from_last_to_axis(out_empty, ax)

    scale = _norm_scale(dst_n, False, norm)
    work = work.contiguous()
    if dst_n % 2 == 0:
        # Tier 3: zero-copy reinterpret real (B, 2M) as complex (B, M), then rfft_unpack
        m = dst_n // 2
        in_real_buf = work.buffer if dst_n == src_n else _pad_or_crop_last_buf(dev, work.buffer, batch, src_n, dst_n, mode=2, is_f64=is_f64)
        z_buf = dev.buffer((batch * m,), cdtype)
        _fft_buf_last(dev, in_real_buf, z_buf, batch, m, False, 1.0, is_f64)
        out_buf = dev.buffer((batch * spec_len,), cdtype)
        if is_f64:
            _k64(dev, "rfft_unpack_f64").dispatch(
                [z_buf, z_buf, out_buf],
                ((batch * spec_len + 255) // 256, 1, 1),
                push=_pack_f64_pc(batch, m, d1=scale),
            )
        else:
            _k32(dev, "rfft_unpack").dispatch(
                [z_buf, z_buf, out_buf],
                ((batch * spec_len + 255) // 256, 1, 1),
                push=_pack_f32_pc(batch, m, f1=scale),
            )
        res = Array(out_buf, out_last_shape, dtype=cdtype)
    else:
        c_buf = _pad_or_crop_last_buf(dev, work.buffer, batch, src_n, dst_n, mode=1, is_f64=is_f64)
        full_out = dev.buffer((batch * dst_n,), cdtype)
        _fft_buf_last(dev, c_buf, full_out, batch, dst_n, False, scale, is_f64)
        res_full = Array(full_out, work.shape[:-1] + (dst_n,), dtype=cdtype)
        res = res_full[..., :spec_len]
    return _from_last_to_axis(res, ax)


def irfft(a: Any, n: Optional[int] = None, axis: int = -1, norm: Optional[str] = None) -> Array:
    """Compute the 1D inverse real FFT (native half-size complex FFT for even output length)."""
    arr, is_f64 = _ensure_complex_array(a)
    if arr.ndim == 0:
        raise ValueError("irfft requires >= 1D array")
    ax = _normalize_axis(axis, arr.ndim)
    work, _ = _to_target_axis_last(arr, ax)
    src_len = work.shape[-1]
    dst_n = 2 * (src_len - 1) if n is None else int(n)
    if dst_n < 1:
        raise ValueError(f"Invalid number of FFT data points ({dst_n}) specified.")
    batch = _prod(work.shape[:-1])
    out_last_shape = work.shape[:-1] + (dst_n,)
    rdtype = float64 if is_f64 else float32
    cdtype = complex128 if is_f64 else complex64
    dev = work.device
    if batch == 0:
        out_empty = Array(_alloc_out(dev, out_last_shape, rdtype), out_last_shape, dtype=rdtype)
        return _from_last_to_axis(out_empty, ax)

    need_len = dst_n // 2 + 1
    work = work.contiguous()
    if src_len != need_len:
        spec_buf = _pad_or_crop_last_buf(dev, work.buffer, batch, src_len, need_len, mode=0, is_f64=is_f64)
    else:
        spec_buf = work.buffer

    if dst_n % 2 == 0:
        m = dst_n // 2
        scale = 2.0 * _norm_scale(dst_n, True, norm)
        z_buf = dev.buffer((batch * m,), cdtype)
        if is_f64:
            _k64(dev, "irfft_pack_f64").dispatch(
                [spec_buf, spec_buf, z_buf],
                ((batch * m + 255) // 256, 1, 1),
                push=_pack_f64_pc(batch, m),
            )
        else:
            _k32(dev, "irfft_pack").dispatch(
                [spec_buf, spec_buf, z_buf],
                ((batch * m + 255) // 256, 1, 1),
                push=_pack_f32_pc(batch, m),
            )
        # Allocate real output buffer directly so zero-copy reinterpret satisfies Array dtype check
        out_buf = dev.buffer((batch * dst_n,), rdtype)
        _fft_buf_last(dev, z_buf, out_buf, batch, m, True, scale, is_f64)
        res = Array(out_buf, out_last_shape, dtype=rdtype)
    else:
        scale = _norm_scale(dst_n, True, norm)
        exp_buf = dev.buffer((batch * dst_n,), cdtype)
        if is_f64:
            _k64(dev, "irfft_hermitian_expand_f64").dispatch(
                [spec_buf, spec_buf, exp_buf],
                ((batch * dst_n + 255) // 256, 1, 1),
                push=_pack_f64_pc(batch, dst_n, need_len),
            )
        else:
            _k32(dev, "irfft_hermitian_expand").dispatch(
                [spec_buf, spec_buf, exp_buf],
                ((batch * dst_n + 255) // 256, 1, 1),
                push=_pack_f32_pc(batch, dst_n, need_len),
            )
        out_c = dev.buffer((batch * dst_n,), cdtype)
        _fft_buf_last(dev, exp_buf, out_c, batch, dst_n, True, scale, is_f64)
        res = _arr.real(Array(out_c, out_last_shape, dtype=cdtype))
    return _from_last_to_axis(res, ax)


def hfft(a: Any, n: Optional[int] = None, axis: int = -1, norm: Optional[str] = None) -> Array:
    """Compute the FFT of a signal with Hermitian symmetry (real spectrum)."""
    arr, is_f64 = _ensure_complex_array(a)
    ax = _normalize_axis(axis, arr.ndim)
    new_n = 2 * (arr.shape[ax] - 1) if n is None else int(n)
    swapped = {"forward": "backward", "backward": "forward", None: "forward", "ortho": "ortho"}.get(norm)
    if swapped is None:
        raise ValueError(f"Invalid norm value {norm!r}")
    return irfft(_arr.conj(arr), n=new_n, axis=ax, norm=swapped)


def ihfft(a: Any, n: Optional[int] = None, axis: int = -1, norm: Optional[str] = None) -> Array:
    """Compute the inverse FFT of a signal with Hermitian symmetry."""
    swapped = {"forward": "backward", "backward": "forward", None: "forward", "ortho": "ortho"}.get(norm)
    if swapped is None:
        raise ValueError(f"Invalid norm value {norm!r}")
    return _arr.conj(rfft(a, n=n, axis=axis, norm=swapped))


def _resolve_s_axes(
    shape: Tuple[int, ...], s: Optional[Sequence[int]], axes: Optional[Sequence[int]]
) -> Tuple[List[int], List[int]]:
    nd = len(shape)
    if axes is not None:
        ax_list = [_normalize_axis(int(a), nd) for a in axes]
    elif s is not None:
        ax_list = list(range(nd - len(s), nd))
    else:
        ax_list = list(range(nd))
    if s is None:
        s_list = [shape[a] for a in ax_list]
    else:
        s_list = [int(v) for v in s]
        if len(s_list) != len(ax_list):
            raise ValueError("Shape and axes have different lengths.")
    return s_list, ax_list


def _c2c_nd(
    a: Any,
    s: Optional[Sequence[int]],
    axes: Optional[Sequence[int]],
    norm: Optional[str],
    inverse: bool,
) -> Array:
    arr, _ = _ensure_complex_array(a)
    s_list, ax_list = _resolve_s_axes(arr.shape, s, axes)
    out = arr
    for si, ax in zip(s_list, ax_list):
        out = _c2c_1d(out, si, ax, norm, inverse=inverse)
    return out


def fftn(
    a: Any,
    s: Optional[Sequence[int]] = None,
    axes: Optional[Sequence[int]] = None,
    norm: Optional[str] = None,
) -> Array:
    return _c2c_nd(a, s, axes, norm, inverse=False)


def ifftn(
    a: Any,
    s: Optional[Sequence[int]] = None,
    axes: Optional[Sequence[int]] = None,
    norm: Optional[str] = None,
) -> Array:
    return _c2c_nd(a, s, axes, norm, inverse=True)


def fft2(
    a: Any,
    s: Optional[Sequence[int]] = None,
    axes: Tuple[int, int] = (-2, -1),
    norm: Optional[str] = None,
) -> Array:
    return fftn(a, s=s, axes=axes, norm=norm)


def ifft2(
    a: Any,
    s: Optional[Sequence[int]] = None,
    axes: Tuple[int, int] = (-2, -1),
    norm: Optional[str] = None,
) -> Array:
    return ifftn(a, s=s, axes=axes, norm=norm)


def rfftn(
    a: Any,
    s: Optional[Sequence[int]] = None,
    axes: Optional[Sequence[int]] = None,
    norm: Optional[str] = None,
) -> Array:
    arr, _ = _ensure_real_array(a)
    s_list, ax_list = _resolve_s_axes(arr.shape, s, axes)
    if not ax_list:
        return arr
    out = rfft(arr, n=s_list[-1], axis=ax_list[-1], norm=norm)
    for si, ax in zip(s_list[:-1], ax_list[:-1]):
        out = fft(out, n=si, axis=ax, norm=norm)
    return out


def irfftn(
    a: Any,
    s: Optional[Sequence[int]] = None,
    axes: Optional[Sequence[int]] = None,
    norm: Optional[str] = None,
) -> Array:
    arr, _ = _ensure_complex_array(a)
    s_list, ax_list = _resolve_s_axes(arr.shape, s, axes)
    if not ax_list:
        return arr
    if s is None:
        s_list[-1] = 2 * (arr.shape[ax_list[-1]] - 1)
    out = arr
    for si, ax in zip(s_list[:-1], ax_list[:-1]):
        out = ifft(out, n=si, axis=ax, norm=norm)
    return irfft(out, n=s_list[-1], axis=ax_list[-1], norm=norm)


def rfft2(
    a: Any,
    s: Optional[Sequence[int]] = None,
    axes: Tuple[int, int] = (-2, -1),
    norm: Optional[str] = None,
) -> Array:
    return rfftn(a, s=s, axes=axes, norm=norm)


def irfft2(
    a: Any,
    s: Optional[Sequence[int]] = None,
    axes: Tuple[int, int] = (-2, -1),
    norm: Optional[str] = None,
) -> Array:
    return irfftn(a, s=s, axes=axes, norm=norm)


# ---------------------------------------------------------------------------
# Frequency & shift helpers
# ---------------------------------------------------------------------------

def fftfreq(
    n: int,
    d: float = 1.0,
    *,
    device: Optional[Device] = None,
    dtype: Optional[object] = None,
) -> Array:
    values = np.fft.fftfreq(int(n), d=float(d))
    return asarray(values, dtype=dtype if dtype is not None else float32, device=device)


def rfftfreq(
    n: int,
    d: float = 1.0,
    *,
    device: Optional[Device] = None,
    dtype: Optional[object] = None,
) -> Array:
    values = np.fft.rfftfreq(int(n), d=float(d))
    return asarray(values, dtype=dtype if dtype is not None else float32, device=device)


def _shift_impl(x: Any, axes: Optional[Union[int, Sequence[int]]], sign: int) -> Array:
    arr = _as_gpu(x)
    if axes is None:
        ax_list = list(range(arr.ndim))
    elif isinstance(axes, (int, np.integer)):
        ax_list = [_normalize_axis(int(axes), arr.ndim)]
    else:
        ax_list = [_normalize_axis(int(a), arr.ndim) for a in axes]
    shifts = [sign * (arr.shape[a] // 2) for a in ax_list]
    return _arr.roll(arr, shifts, axis=ax_list)


def fftshift(x: Any, axes: Optional[Union[int, Sequence[int]]] = None) -> Array:
    return _shift_impl(x, axes, sign=1)


def ifftshift(x: Any, axes: Optional[Union[int, Sequence[int]]] = None) -> Array:
    return _shift_impl(x, axes, sign=-1)


# ---------------------------------------------------------------------------
# DCT / DST (Types I, II, III, IV) on GPU via FFT
# ---------------------------------------------------------------------------

def _dct_scale(n: int, kind: int, norm: Optional[str]) -> float:
    eff = 2 * (n - 1) if kind == 1 else 2 * n
    if norm is None or norm == "backward":
        return 1.0
    if norm == "forward":
        return 1.0 / eff
    if norm == "ortho":
        return 1.0 / math.sqrt(eff)
    raise ValueError(f"Invalid norm value {norm!r}; expected None, 'backward', 'ortho', or 'forward'")


def _dct_1d_last(x: Array, kind: int, norm: Optional[str]) -> Array:
    if x.dtype != float32:
        x = x.astype(float32)
    dev = x.device
    batch = _prod(x.shape[:-1])
    n = x.shape[-1]
    if batch == 0 or n == 0:
        return _arr.copy(x)
    x = x.contiguous()
    if kind == 1:
        if n < 2:
            raise ValueError("DCT/DST type 1 requires length >= 2 along transform axis")
        L = 2 * (n - 1)
        ext = dev.buffer((batch * L,), np.float32)
        _k32(dev, "dct1_extend").dispatch([x.buffer, x.buffer, ext], ((batch * L + 255) // 256, 1, 1), push=_pack_f32_pc(batch, n))
        spec = rfft(Array(ext, x.shape[:-1] + (L,), dtype=float32), n=L, axis=-1, norm="backward")
        out = _arr.real(spec)
        s = _dct_scale(n, 1, norm)
        return out * s if s != 1.0 else out
    if kind == 2:
        reord = dev.buffer((batch * n,), np.float32)
        _k32(dev, "dct2_reorder").dispatch([x.buffer, x.buffer, reord], ((batch * n + 255) // 256, 1, 1), push=_pack_f32_pc(batch, n))
        spec = rfft(Array(reord, x.shape, dtype=float32), n=n, axis=-1, norm="backward")
        out = dev.buffer((batch * n,), np.float32)
        ortho = 1 if norm == "ortho" else 0
        scale = 1.0 if (norm in (None, "backward", "ortho")) else (1.0 / (2.0 * n))
        spec = spec.contiguous()
        _k32(dev, "dct2_post").dispatch(
            [spec.buffer, spec.buffer, out],
            ((batch * n + 255) // 256, 1, 1),
            push=_pack_f32_pc(batch, n, ortho, f1=scale),
        )
        return Array(out, x.shape, dtype=float32)
    if kind == 3:
        spec_len = n // 2 + 1
        z_buf = dev.buffer((batch * spec_len,), np.complex64)
        ortho = 1 if norm == "ortho" else 0
        _k32(dev, "dct3_pre").dispatch(
            [x.buffer, x.buffer, z_buf],
            ((batch * spec_len + 255) // 256, 1, 1),
            push=_pack_f32_pc(batch, n, ortho),
        )
        v = irfft(Array(z_buf, x.shape[:-1] + (spec_len,), dtype=complex64), n=n, axis=-1, norm="backward")
        if norm in (None, "backward"):
            scale = float(n)
        elif norm == "ortho":
            scale = 1.0
        elif norm == "forward":
            scale = 0.5
        else:
            raise ValueError(f"Invalid norm value {norm!r}")
        out = dev.buffer((batch * n,), np.float32)
        v = v.contiguous()
        _k32(dev, "dct3_unshuffle").dispatch(
            [v.buffer, v.buffer, out],
            ((batch * n + 255) // 256, 1, 1),
            push=_pack_f32_pc(batch, n, f1=scale),
        )
        return Array(out, x.shape, dtype=float32)
    if kind == 4:
        m = 2 * n
        pre = dev.buffer((batch * m,), np.complex64)
        _k32(dev, "dct4_pre").dispatch([x.buffer, x.buffer, pre], ((batch * m + 255) // 256, 1, 1), push=_pack_f32_pc(batch, n))
        spec = dev.buffer((batch * m,), np.complex64)
        _fft_buf_last(dev, pre, spec, batch, m, False, 1.0, False)
        out = dev.buffer((batch * n,), np.float32)
        scale = _dct_scale(n, 4, norm)
        _k32(dev, "dct4_post").dispatch([spec, spec, out], ((batch * n + 255) // 256, 1, 1), push=_pack_f32_pc(batch, n, f1=scale))
        return Array(out, x.shape, dtype=float32)
    raise ValueError(f"Unsupported DCT type {kind}; expected 1, 2, 3, or 4")


def _sign_alt_last(x: Array) -> Array:
    batch = _prod(x.shape[:-1])
    n = x.shape[-1]
    out = x.device.buffer((max(1, batch * n),), np.float32)
    if batch * n > 0:
        x = x.contiguous()
        _k32(x.device, "sign_alt_flip").dispatch([x.buffer, x.buffer, out], ((batch * n + 255) // 256, 1, 1), push=_pack_f32_pc(batch, n))
    return Array(out, x.shape, dtype=float32)


def _dst_1d_last(x: Array, kind: int, norm: Optional[str]) -> Array:
    if x.dtype != float32:
        x = x.astype(float32)
    dev = x.device
    batch = _prod(x.shape[:-1])
    n = x.shape[-1]
    if batch == 0 or n == 0:
        return _arr.copy(x)
    x = x.contiguous()
    if kind == 1:
        if n < 2:
            raise ValueError("DCT/DST type 1 requires length >= 2 along transform axis")
        L = 2 * (n + 1)
        ext = dev.buffer((batch * L,), np.float32)
        _k32(dev, "dst1_extend").dispatch([x.buffer, x.buffer, ext], ((batch * L + 255) // 256, 1, 1), push=_pack_f32_pc(batch, n))
        spec = rfft(Array(ext, x.shape[:-1] + (L,), dtype=float32), n=L, axis=-1, norm="backward")
        out = dev.buffer((batch * n,), np.float32)
        scale = 1.0 if norm in (None, "backward") else (1.0 / math.sqrt(L) if norm == "ortho" else 1.0 / L)
        spec = spec.contiguous()
        _k32(dev, "dst1_extract").dispatch([spec.buffer, spec.buffer, out], ((batch * n + 255) // 256, 1, 1), push=_pack_f32_pc(batch, n, f1=scale))
        return Array(out, x.shape, dtype=float32)
    if kind == 2:
        return _arr.flip(_dct_1d_last(_sign_alt_last(x), 2, norm), axis=-1)
    if kind == 3:
        return _sign_alt_last(_dct_1d_last(_arr.flip(x, axis=-1), 3, norm))
    if kind == 4:
        return _arr.flip(_dct_1d_last(_sign_alt_last(x), 4, norm), axis=-1)
    raise ValueError(f"Unsupported DST type {kind}; expected 1, 2, 3, or 4")


def _inv_norm(norm: Optional[str]) -> str:
    if norm is None or norm == "backward":
        return "forward"
    if norm == "forward":
        return "backward"
    return "ortho"


def dct(x: Any, type: int = 2, n: Optional[int] = None, axis: int = -1, norm: Optional[str] = None) -> Array:
    arr, _ = _ensure_real_array(x)
    ax = _normalize_axis(axis, arr.ndim)
    work, _ = _to_target_axis_last(arr, ax)
    if n is not None and int(n) != work.shape[-1]:
        work = work.contiguous()
        b = _prod(work.shape[:-1])
        buf = _pad_or_crop_last_buf(work.device, work.buffer, b, work.shape[-1], int(n), mode=2, is_f64=False)
        work = Array(buf, work.shape[:-1] + (int(n),), dtype=float32)
    return _from_last_to_axis(_dct_1d_last(work, int(type), norm), ax)


def idct(x: Any, type: int = 2, n: Optional[int] = None, axis: int = -1, norm: Optional[str] = None) -> Array:
    inv_t = {1: 1, 2: 3, 3: 2, 4: 4}.get(int(type))
    if inv_t is None:
        raise ValueError(f"Unsupported DCT type {type}")
    return dct(x, type=inv_t, n=n, axis=axis, norm=_inv_norm(norm))


def dst(x: Any, type: int = 2, n: Optional[int] = None, axis: int = -1, norm: Optional[str] = None) -> Array:
    arr, _ = _ensure_real_array(x)
    ax = _normalize_axis(axis, arr.ndim)
    work, _ = _to_target_axis_last(arr, ax)
    if n is not None and int(n) != work.shape[-1]:
        work = work.contiguous()
        b = _prod(work.shape[:-1])
        buf = _pad_or_crop_last_buf(work.device, work.buffer, b, work.shape[-1], int(n), mode=2, is_f64=False)
        work = Array(buf, work.shape[:-1] + (int(n),), dtype=float32)
    return _from_last_to_axis(_dst_1d_last(work, int(type), norm), ax)


def idst(x: Any, type: int = 2, n: Optional[int] = None, axis: int = -1, norm: Optional[str] = None) -> Array:
    inv_t = {1: 1, 2: 3, 3: 2, 4: 4}.get(int(type))
    if inv_t is None:
        raise ValueError(f"Unsupported DST type {type}")
    return dst(x, type=inv_t, n=n, axis=axis, norm=_inv_norm(norm))


def _nd_trig(fn, x: Any, type: int, s, axes, norm: Optional[str]) -> Array:
    arr, _ = _ensure_real_array(x)
    s_list, ax_list = _resolve_s_axes(arr.shape, s, axes)
    out = arr
    for si, ax in zip(s_list, ax_list):
        out = fn(out, type=type, n=si, axis=ax, norm=norm)
    return out


def dctn(x: Any, type: int = 2, s: Optional[Sequence[int]] = None, axes: Optional[Sequence[int]] = None, norm: Optional[str] = None) -> Array:
    return _nd_trig(dct, x, type, s, axes, norm)


def idctn(x: Any, type: int = 2, s: Optional[Sequence[int]] = None, axes: Optional[Sequence[int]] = None, norm: Optional[str] = None) -> Array:
    return _nd_trig(idct, x, type, s, axes, norm)


def dstn(x: Any, type: int = 2, s: Optional[Sequence[int]] = None, axes: Optional[Sequence[int]] = None, norm: Optional[str] = None) -> Array:
    return _nd_trig(dst, x, type, s, axes, norm)


def idstn(x: Any, type: int = 2, s: Optional[Sequence[int]] = None, axes: Optional[Sequence[int]] = None, norm: Optional[str] = None) -> Array:
    return _nd_trig(idst, x, type, s, axes, norm)


# ---------------------------------------------------------------------------
# Convolution (fftconvolve) & STFT / ISTFT
# ---------------------------------------------------------------------------

def fftconvolve(
    in1: Any,
    in2: Any,
    mode: str = "full",
    axes: Optional[Union[int, Sequence[int]]] = None,
) -> Array:
    """Convolve two ND arrays using GPU FFTs (matching ``scipy.signal.fftconvolve``)."""
    if mode not in ("full", "same", "valid"):
        raise ValueError(f"mode must be 'full', 'same', or 'valid' (got {mode!r})")
    dev = in1.device if isinstance(in1, Array) else (in2.device if isinstance(in2, Array) else default_device())
    a = _as_gpu(in1, device=dev)
    b = _as_gpu(in2, device=dev)
    if a.ndim != b.ndim:
        raise ValueError(f"in1 and in2 should have the same dimensionality (got {a.ndim} and {b.ndim})")
    if a.ndim == 0:
        return a * b
    if axes is None:
        ax_list = list(range(a.ndim))
    elif isinstance(axes, (int, np.integer)):
        ax_list = [_normalize_axis(int(axes), a.ndim)]
    else:
        ax_list = [_normalize_axis(int(ax), a.ndim) for ax in axes]

    full_lens = [a.shape[ax] + b.shape[ax] - 1 for ax in ax_list]
    fft_lens = [next_fast_len(L) for L in full_lens]
    is_cplx = _is_complex_dtype(a.dtype) or _is_complex_dtype(b.dtype)
    if is_cplx:
        sp1 = fftn(a, s=fft_lens, axes=ax_list)
        sp2 = fftn(b, s=fft_lens, axes=ax_list)
        conv = ifftn(sp1 * sp2, s=fft_lens, axes=ax_list)
    else:
        sp1 = rfftn(a, s=fft_lens, axes=ax_list)
        sp2 = rfftn(b, s=fft_lens, axes=ax_list)
        conv = irfftn(sp1 * sp2, s=fft_lens, axes=ax_list)

    # Crop to full/same/valid per convolved axis
    key = [slice(None)] * a.ndim
    for ax, full_L in zip(ax_list, full_lens):
        if mode == "full":
            key[ax] = slice(0, full_L)
        elif mode == "same":
            start = (full_L - a.shape[ax]) // 2
            key[ax] = slice(start, start + a.shape[ax])
        else:
            start = builtins.min(a.shape[ax], b.shape[ax]) - 1
            length = abs(a.shape[ax] - b.shape[ax]) + 1
            key[ax] = slice(start, start + length)
    return conv[tuple(key)]


def _make_window(window: Any, nperseg: int, device: Device) -> Array:
    if isinstance(window, str):
        name = window.lower()
        if name in ("hann", "hanning"):
            w = np.hanning(nperseg).astype(np.float32)
            # Periodic hann window matches scipy.signal.stft (get_window("hann", n, fftbins=True))
            if nperseg > 1:
                w = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(nperseg) / nperseg)).astype(np.float32)
        elif name == "hamming":
            w = (0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(nperseg) / nperseg)).astype(np.float32)
        elif name in ("boxcar", "rectangular", "ones"):
            w = np.ones(nperseg, dtype=np.float32)
        else:
            raise ValueError(f"Unsupported window name {window!r}; pass a 1D array or 'hann'/'hamming'/'boxcar'")
        return asarray(w, dtype=float32, device=device)
    w_arr = _as_gpu(window, device=device).astype(float32)
    if w_arr.ndim != 1 or w_arr.size != nperseg:
        raise ValueError(f"window must be 1D of length {nperseg} (got shape {w_arr.shape})")
    return w_arr


def stft(
    x: Any,
    fs: float = 1.0,
    window: Any = "hann",
    nperseg: int = 256,
    noverlap: Optional[int] = None,
    nfft: Optional[int] = None,
    boundary: Optional[str] = "zeros",
    padded: bool = True,
    axis: int = -1,
) -> Tuple[Array, Array, Array]:
    """Compute GPU Short-Time Fourier Transform returning ``(freqs, times, Zxx)``."""
    arr, _ = _ensure_real_array(x)
    ax = _normalize_axis(axis, arr.ndim)
    work, _ = _to_target_axis_last(arr, ax)
    nper = int(nperseg)
    nover = nper // 2 if noverlap is None else int(noverlap)
    hop = nper - nover
    if hop <= 0:
        raise ValueError("noverlap must be strictly less than nperseg")
    nf = nper if nfft is None else int(nfft)
    if nf < nper:
        raise ValueError("nfft must be >= nperseg")

    sig_len = work.shape[-1]
    if boundary == "zeros":
        pad_left = nper // 2
        eff_len = sig_len + nper
    elif boundary is None:
        pad_left = 0
        eff_len = sig_len
    else:
        raise ValueError(f"Unsupported boundary {boundary!r}; expected 'zeros' or None")

    if padded and eff_len >= nper:
        n_frames = 1 + int(math.ceil((eff_len - nper) / hop))
    else:
        n_frames = builtins.max(0, 1 + (eff_len - nper) // hop)

    batch = _prod(work.shape[:-1])
    dev = work.device
    win = _make_window(window, nper, dev)
    framed = dev.buffer((max(1, batch * n_frames * nf),), np.float32)
    if batch * n_frames * nf > 0:
        work = work.contiguous()
        win = win.contiguous()
        _k32(dev, "stft_frame_window").dispatch(
            [work.buffer, win.buffer, framed],
            ((batch * n_frames * nf + 255) // 256, 1, 1),
            push=_pack_f32_pc(batch, sig_len, nper, hop, n_frames, nf, i0=pad_left),
        )
    frames_arr = Array(framed, work.shape[:-1] + (n_frames, nf), dtype=float32)
    win_sum = float(np.sum(win.to_numpy()))
    zxx = rfft(frames_arr, n=nf, axis=-1, norm="backward")
    if win_sum != 0.0:
        zxx = zxx / win_sum
    # Match scipy layout (..., freq, time)
    zxx = _arr.swapaxes(zxx, -2, -1)
    freqs = rfftfreq(nf, d=1.0 / float(fs), device=dev)
    times = asarray(((np.arange(n_frames, dtype=np.float32) * hop + nper // 2 - pad_left) / float(fs)), device=dev)
    return freqs, times, zxx


def istft(
    Zxx: Any,
    fs: float = 1.0,
    window: Any = "hann",
    nperseg: Optional[int] = None,
    noverlap: Optional[int] = None,
    nfft: Optional[int] = None,
    input_onesided: bool = True,
    boundary: bool = True,
    time_axis: int = -1,
    freq_axis: int = -2,
) -> Tuple[Array, Array]:
    """Compute atomic-free deterministic GPU inverse STFT returning ``(times, x)``."""
    arr, _ = _ensure_complex_array(Zxx)
    if arr.ndim < 2:
        raise ValueError("Zxx must have at least 2 dimensions")
    ta = _normalize_axis(time_axis, arr.ndim)
    fa = _normalize_axis(freq_axis, arr.ndim)
    if ta == fa:
        raise ValueError("time_axis and freq_axis must differ")
    rem = [i for i in range(arr.ndim) if i not in (ta, fa)]
    work = _arr.permute_dims(arr, tuple(rem + [ta, fa]))  # (..., n_frames, n_freq)

    n_frames = work.shape[-2]
    n_freq = work.shape[-1]
    if nfft is None:
        nf = 2 * (n_freq - 1) if input_onesided else n_freq
    else:
        nf = int(nfft)
    nper = nf if nperseg is None else int(nperseg)
    nover = nper // 2 if noverlap is None else int(noverlap)
    hop = nper - nover
    if hop <= 0:
        raise ValueError("noverlap must be strictly less than nperseg")

    dev = work.device
    win = _make_window(window, nper, dev)
    win_sum = float(np.sum(win.to_numpy()))
    spec = work * win_sum if win_sum != 0.0 else work
    if input_onesided:
        frames = irfft(spec, n=nf, axis=-1, norm="backward")
    else:
        frames = _arr.real(ifft(spec, n=nf, axis=-1, norm="backward"))

    total_len = (n_frames - 1) * hop + nper if n_frames > 0 else 0
    pad_left = (nper // 2) if boundary else 0
    out_len = builtins.max(0, total_len - nper) if boundary else total_len
    batch = _prod(work.shape[:-2])
    out_buf = dev.buffer((max(1, batch * out_len),), np.float32)
    if batch * out_len > 0:
        frames = frames.contiguous()
        win = win.contiguous()
        _k32(dev, "istft_overlap_add").dispatch(
            [frames.buffer, win.buffer, out_buf],
            ((batch * out_len + 255) // 256, 1, 1),
            push=_pack_f32_pc(batch, out_len, nper, hop, n_frames, nf, i0=pad_left),
        )
    out_arr = Array(out_buf, work.shape[:-2] + (out_len,), dtype=float32)
    times = asarray((np.arange(out_len, dtype=np.float32) / float(fs)), device=dev)
    return times, out_arr


# ---------------------------------------------------------------------------
# Zero-dependency scipy.fft uarray backend protocol
# ---------------------------------------------------------------------------

_SCIPY_FFT_DISPATCH = {
    "fft": fft,
    "ifft": ifft,
    "fft2": fft2,
    "ifft2": ifft2,
    "fftn": fftn,
    "ifftn": ifftn,
    "rfft": rfft,
    "irfft": irfft,
    "rfft2": rfft2,
    "irfft2": irfft2,
    "rfftn": rfftn,
    "irfftn": irfftn,
    "hfft": hfft,
    "ihfft": ihfft,
    "dct": dct,
    "idct": idct,
    "dctn": dctn,
    "idctn": idctn,
    "dst": dst,
    "idst": idst,
    "dstn": dstn,
    "idstn": idstn,
    "next_fast_len": next_fast_len,
}


class _ScipyFftBackend:
    """Zero-dep ``scipy.fft.set_backend(pahoe.fft.scipy_backend())`` adapter."""

    __ua_domain__ = "numpy.scipy.fft"

    def __init__(self, device: Optional[Device] = None):
        self._device = device

    def __ua_function__(self, method, args, kwargs):
        name = getattr(method, "__name__", None)
        fn = _SCIPY_FFT_DISPATCH.get(name)
        if fn is None:
            return NotImplemented
        if name == "next_fast_len":
            return fn(*args, **kwargs)
        # Drop SciPy-only CPU kwargs not applicable on Vulkan
        kw = {k: v for k, v in kwargs.items() if k not in ("overwrite_x", "workers", "plan")}
        had_pahoe = isinstance(args[0], Array) if args else False
        res = fn(*args, **kw)
        if had_pahoe:
            return res
        return res.to_numpy()


def scipy_backend(device: Optional[Device] = None) -> _ScipyFftBackend:
    """Return a uarray backend object usable with ``with scipy.fft.set_backend(...):``."""
    return _ScipyFftBackend(device=device)


# Wire array_api.fft lazily without circular imports
_arr.array_api.fft = types.SimpleNamespace(
    fft=fft,
    ifft=ifft,
    fft2=fft2,
    ifft2=ifft2,
    fftn=fftn,
    ifftn=ifftn,
    rfft=rfft,
    irfft=irfft,
    rfft2=rfft2,
    irfft2=irfft2,
    rfftn=rfftn,
    irfftn=irfftn,
    hfft=hfft,
    ihfft=ihfft,
    fftfreq=fftfreq,
    rfftfreq=rfftfreq,
    fftshift=fftshift,
    ifftshift=ifftshift,
)

__all__ = [
    "dct",
    "dctn",
    "dst",
    "dstn",
    "fft",
    "fft2",
    "fftconvolve",
    "fftfreq",
    "fftn",
    "fftshift",
    "hfft",
    "idct",
    "idctn",
    "idst",
    "idstn",
    "ifft",
    "ifft2",
    "ifftn",
    "ifftshift",
    "ihfft",
    "irfft",
    "irfft2",
    "irfftn",
    "istft",
    "next_fast_len",
    "rfft",
    "rfft2",
    "rfftfreq",
    "rfftn",
    "scipy_backend",
    "stft",
]
