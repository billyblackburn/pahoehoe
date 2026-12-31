"""GPU-accelerated 1D/2D image & signal filters (``scipy.ndimage`` & ``scikit-image`` APIs).

Zero required dependencies beyond NumPy — neither ``scipy`` nor ``scikit-image`` is imported.
Preserves GPU residency when passed a ``pahoe.Array`` and returns NumPy arrays when passed
NumPy / array-like inputs.
"""

from __future__ import annotations

import builtins
import math
import struct
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

from .array import (
    Array,
    _alloc_out,
    _normalize_axis,
    _prod,
    arange,
    argwhere,
    asarray,
    default_device,
    float32,
    histogram,
    meshgrid,
    sqrt,
)
from .runtime import Device

_FILTER_SHADER = "ndimage/filters.slang"

_BORDER_MODES = {
    "reflect": 0,
    "nearest": 1,
    "wrap": 2,
    "constant": 3,
}


def _pack_nd_pc(
    n: int,
    outer: int = 1,
    axis_len: int = 1,
    inner: int = 1,
    k_h: int = 1,
    k_w: int = 1,
    mode: int = 0,
    flags: int = 0,
    cval: float = 0.0,
    p0: float = 0.0,
    p1: float = 0.0,
) -> bytes:
    return struct.pack(
        "<8I3fI",
        int(n),
        int(outer),
        int(axis_len),
        int(inner),
        int(k_h),
        int(k_w),
        int(mode),
        int(flags),
        float(cval),
        float(p0),
        float(p1),
        0,
    )


def _mode_code(mode: str) -> int:
    if mode not in _BORDER_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {tuple(_BORDER_MODES)}")
    return _BORDER_MODES[mode]


def _resolve_input(x: Any, device: Optional[Device]) -> Tuple[Array, builtins.bool, Device]:
    is_gpu = isinstance(x, Array)
    dev = device or (x.device if is_gpu else default_device())
    arr = x if is_gpu else asarray(np.asarray(x, dtype=np.float32), dtype=float32, device=dev)
    if arr.dtype != float32:
        arr = arr.astype(float32)
    return arr.contiguous(), is_gpu, dev


def _return_like(arr: Array, is_gpu: builtins.bool) -> Union[Array, np.ndarray]:
    return arr if is_gpu else arr.to_numpy()


def _as_2d_or_batch(arr: Array, op: str) -> Tuple[Array, Tuple[int, ...], int, int, int]:
    if arr.ndim < 2:
        raise ValueError(f"{op} expects at least a 2D array (got shape {arr.shape})")
    orig_shape = arr.shape
    H, W = orig_shape[-2], orig_shape[-1]
    batch = _prod(orig_shape[:-2]) if arr.ndim > 2 else 1
    return arr, orig_shape, batch, H, W


def _normalize_pair(val: Union[int, float, Sequence[int], Sequence[float]]) -> Tuple[float, float]:
    if isinstance(val, (int, float, np.number)):
        return float(val), float(val)
    seq = tuple(float(v) for v in val)
    if len(seq) != 2:
        raise ValueError(f"Expected scalar or length-2 sequence, got {val!r}")
    return seq[0], seq[1]


def _normalize_size_2d(size: Union[int, Sequence[int]]) -> Tuple[int, int]:
    sy, sx = _normalize_pair(size)
    iy, ix = int(sy), int(sx)
    if iy < 1 or ix < 1:
        raise ValueError(f"Filter size must be >= 1, got {size!r}")
    return iy, ix


# ---------------------------------------------------------------------------
# 1D & 2D correlation / convolution
# ---------------------------------------------------------------------------


def _correlate1d_impl(
    arr: Array,
    weights: Any,
    axis: int,
    mode: str,
    cval: float,
    *,
    is_conv: builtins.bool,
) -> Array:
    dev = arr.device
    ax = _normalize_axis(axis, arr.ndim)
    w_arr = (
        weights.astype(float32)
        if isinstance(weights, Array)
        else asarray(np.asarray(weights, dtype=np.float32), dtype=float32, device=dev)
    )
    if w_arr.ndim != 1 or w_arr.size == 0:
        raise ValueError(f"weights must be a non-empty 1D array, got shape {w_arr.shape}")
    arr = arr.contiguous()
    w_arr = w_arr.contiguous()

    outer = _prod(arr.shape[:ax])
    axis_len = arr.shape[ax]
    inner = _prod(arr.shape[ax + 1 :])
    n = arr.size
    out_buf = _alloc_out(dev, arr.shape, float32)
    if n > 0:
        kern = dev.cached_kernel(_FILTER_SHADER, entry="convolve1d_f32", num_buffers=4, push_bytes=48)
        push = _pack_nd_pc(
            n,
            outer=outer,
            axis_len=axis_len,
            inner=inner,
            k_h=w_arr.size,
            mode=_mode_code(mode),
            flags=1 if is_conv else 0,
            cval=cval,
        )
        kern.dispatch([arr.buffer, w_arr.buffer, w_arr.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, arr.shape, dtype=float32)


def correlate1d(
    input: Any,
    weights: Any,
    axis: int = -1,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Calculate a 1D correlation along the given axis on GPU."""
    arr, is_gpu, _ = _resolve_input(input, device)
    return _return_like(_correlate1d_impl(arr, weights, axis, mode, cval, is_conv=False), is_gpu)


def convolve1d(
    input: Any,
    weights: Any,
    axis: int = -1,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Calculate a 1D convolution along the given axis on GPU."""
    arr, is_gpu, _ = _resolve_input(input, device)
    return _return_like(_correlate1d_impl(arr, weights, axis, mode, cval, is_conv=True), is_gpu)


def _correlate2d_impl(
    arr: Array,
    weights: Any,
    mode: str,
    cval: float,
    *,
    is_conv: builtins.bool,
) -> Array:
    dev = arr.device
    arr, orig_shape, batch, H, W = _as_2d_or_batch(arr, "convolve" if is_conv else "correlate")
    w_arr = (
        weights.astype(float32)
        if isinstance(weights, Array)
        else asarray(np.asarray(weights, dtype=np.float32), dtype=float32, device=dev)
    )
    if w_arr.ndim != 2 or w_arr.size == 0:
        raise ValueError(f"2D weights must be a non-empty 2D array, got shape {w_arr.shape}")
    arr = arr.contiguous()
    w_arr = w_arr.contiguous()
    kh, kw = w_arr.shape
    n = arr.size
    out_buf = _alloc_out(dev, orig_shape, float32)
    if n > 0:
        kern = dev.cached_kernel(_FILTER_SHADER, entry="convolve2d_f32", num_buffers=4, push_bytes=48)
        push = _pack_nd_pc(
            n,
            outer=H,
            axis_len=W,
            inner=batch,
            k_h=kh,
            k_w=kw,
            mode=_mode_code(mode),
            flags=1 if is_conv else 0,
            cval=cval,
        )
        kern.dispatch([arr.buffer, w_arr.buffer, w_arr.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, orig_shape, dtype=float32)


def correlate(
    input: Any,
    weights: Any,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """2D (or batched ``(..., H, W)``) correlation on GPU."""
    arr, is_gpu, _ = _resolve_input(input, device)
    return _return_like(_correlate2d_impl(arr, weights, mode, cval, is_conv=False), is_gpu)


def convolve(
    input: Any,
    weights: Any,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """2D (or batched ``(..., H, W)``) convolution on GPU."""
    arr, is_gpu, _ = _resolve_input(input, device)
    return _return_like(_correlate2d_impl(arr, weights, mode, cval, is_conv=True), is_gpu)


# ---------------------------------------------------------------------------
# Gaussian, uniform & edge/derivative filters
# ---------------------------------------------------------------------------


def _gaussian_kernel1d(sigma: float, order: int = 0, truncate: float = 4.0) -> np.ndarray:
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma!r}")
    radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    sigma2 = sigma * sigma
    phi = np.exp(-0.5 / sigma2 * x * x)
    phi = phi / phi.sum()
    if order == 0:
        return phi.astype(np.float32)
    if order == 1:
        return (-x / sigma2 * phi).astype(np.float32)
    if order == 2:
        return ((x * x / sigma2 - 1.0) / sigma2 * phi).astype(np.float32)
    raise ValueError(f"Gaussian derivative order must be 0, 1, or 2 (got {order})")


def gaussian_filter1d(
    input: Any,
    sigma: float,
    axis: int = -1,
    order: int = 0,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    truncate: float = 4.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """1D Gaussian (or 1st/2nd derivative) filter on GPU."""
    arr, is_gpu, _ = _resolve_input(input, device)
    if float(sigma) == 0.0 and order == 0:
        return _return_like(arr, is_gpu)
    k = _gaussian_kernel1d(float(sigma), order=int(order), truncate=float(truncate))
    # correlate1d matches scipy.ndimage.gaussian_filter1d sign convention on derivatives.
    return _return_like(_correlate1d_impl(arr, k, axis, mode, cval, is_conv=False), is_gpu)


def gaussian_filter(
    input: Any,
    sigma: Union[float, Sequence[float]],
    *,
    order: Union[int, Sequence[int]] = 0,
    mode: str = "reflect",
    cval: float = 0.0,
    truncate: float = 4.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Separable ND Gaussian filter (applies ``gaussian_filter1d`` per axis) on GPU."""
    arr, is_gpu, _ = _resolve_input(input, device)
    if isinstance(sigma, (int, float, np.number)):
        sigmas = [float(sigma)] * arr.ndim
    else:
        sigmas = [float(s) for s in sigma]
        if len(sigmas) != arr.ndim:
            raise ValueError(f"sigma length ({len(sigmas)}) must match input ndim ({arr.ndim})")
    if isinstance(order, (int, np.integer)):
        orders = [int(order)] * arr.ndim
    else:
        orders = [int(o) for o in order]
        if len(orders) != arr.ndim:
            raise ValueError(f"order length ({len(orders)}) must match input ndim ({arr.ndim})")

    cur = arr
    for ax, (sig, ord_i) in enumerate(zip(sigmas, orders)):
        if sig == 0.0 and ord_i == 0:
            continue
        k = _gaussian_kernel1d(sig, order=ord_i, truncate=float(truncate))
        cur = _correlate1d_impl(cur, k, ax, mode, cval, is_conv=False)
    return _return_like(cur, is_gpu)


def uniform_filter1d(
    input: Any,
    size: int = 3,
    axis: int = -1,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """1D box/uniform moving-average filter on GPU."""
    if size < 1:
        raise ValueError(f"size must be >= 1, got {size}")
    arr, is_gpu, _ = _resolve_input(input, device)
    k = np.full((int(size),), 1.0 / float(size), dtype=np.float32)
    return _return_like(_correlate1d_impl(arr, k, axis, mode, cval, is_conv=False), is_gpu)


def uniform_filter(
    input: Any,
    size: Union[int, Sequence[int]] = 3,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Separable ND box/uniform filter on GPU."""
    arr, is_gpu, _ = _resolve_input(input, device)
    if isinstance(size, (int, np.integer)):
        sizes = [int(size)] * arr.ndim
    else:
        sizes = [int(s) for s in size]
        if len(sizes) != arr.ndim:
            raise ValueError(f"size length ({len(sizes)}) must match input ndim ({arr.ndim})")
    cur = arr
    for ax, s in enumerate(sizes):
        if s < 1:
            raise ValueError(f"size must be >= 1, got {s}")
        if s == 1:
            continue
        k = np.full((s,), 1.0 / float(s), dtype=np.float32)
        cur = _correlate1d_impl(cur, k, ax, mode, cval, is_conv=False)
    return _return_like(cur, is_gpu)


def _separable_edge(
    arr: Array,
    axis: int,
    deriv: np.ndarray,
    smooth: np.ndarray,
    mode: str,
    cval: float,
) -> Array:
    ax = _normalize_axis(axis, arr.ndim)
    cur = _correlate1d_impl(arr, deriv, ax, mode, cval, is_conv=False)
    for d in range(arr.ndim):
        if d != ax:
            cur = _correlate1d_impl(cur, smooth, d, mode, cval, is_conv=False)
    return cur


def sobel(
    input: Any,
    axis: Optional[int] = None,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Sobel edge filter (per-axis matching ``scipy.ndimage.sobel``, or magnitude if ``axis=None``)."""
    arr, is_gpu, _ = _resolve_input(input, device)
    deriv = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    smooth = np.array([1.0, 2.0, 1.0], dtype=np.float32)
    if axis is not None:
        return _return_like(_separable_edge(arr, axis, deriv, smooth, mode, cval), is_gpu)
    gy = _separable_edge(arr, -2, deriv, smooth, mode, cval)
    gx = _separable_edge(arr, -1, deriv, smooth, mode, cval)
    return _return_like(sqrt(gy * gy + gx * gx), is_gpu)


def prewitt(
    input: Any,
    axis: Optional[int] = None,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Prewitt edge filter (per-axis or magnitude when ``axis=None``)."""
    arr, is_gpu, _ = _resolve_input(input, device)
    deriv = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    smooth = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    if axis is not None:
        return _return_like(_separable_edge(arr, axis, deriv, smooth, mode, cval), is_gpu)
    gy = _separable_edge(arr, -2, deriv, smooth, mode, cval)
    gx = _separable_edge(arr, -1, deriv, smooth, mode, cval)
    return _return_like(sqrt(gy * gy + gx * gx), is_gpu)


def scharr(
    input: Any,
    axis: Optional[int] = None,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Scharr rotational-invariance edge filter (per-axis or magnitude when ``axis=None``)."""
    arr, is_gpu, _ = _resolve_input(input, device)
    deriv = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    smooth = np.array([3.0, 10.0, 3.0], dtype=np.float32)
    if axis is not None:
        return _return_like(_separable_edge(arr, axis, deriv, smooth, mode, cval), is_gpu)
    gy = _separable_edge(arr, -2, deriv, smooth, mode, cval)
    gx = _separable_edge(arr, -1, deriv, smooth, mode, cval)
    return _return_like(sqrt(gy * gy + gx * gx), is_gpu)


def laplace(
    input: Any,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Discrete 2D Laplacian filter (matching ``scipy.ndimage.laplace``)."""
    arr, is_gpu, _ = _resolve_input(input, device)
    k = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    return _return_like(_correlate2d_impl(arr, k, mode, cval, is_conv=False), is_gpu)


def gaussian_laplace(
    input: Any,
    sigma: Union[float, Sequence[float]],
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    truncate: float = 4.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Laplacian of Gaussian (LoG) filter on GPU."""
    arr, is_gpu, _ = _resolve_input(input, device)
    if isinstance(sigma, (int, float, np.number)):
        sigmas = [float(sigma)] * arr.ndim
    else:
        sigmas = [float(s) for s in sigma]
    acc: Optional[Array] = None
    for d in range(arr.ndim):
        cur = arr
        for ax in range(arr.ndim):
            k = _gaussian_kernel1d(sigmas[ax], order=2 if ax == d else 0, truncate=float(truncate))
            cur = _correlate1d_impl(cur, k, ax, mode, cval, is_conv=False)
        acc = cur if acc is None else (acc + cur)
    assert acc is not None
    return _return_like(acc, is_gpu)


def gaussian_gradient_magnitude(
    input: Any,
    sigma: Union[float, Sequence[float]],
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    truncate: float = 4.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Magnitude of Gaussian gradient on GPU."""
    arr, is_gpu, _ = _resolve_input(input, device)
    if isinstance(sigma, (int, float, np.number)):
        sigmas = [float(sigma)] * arr.ndim
    else:
        sigmas = [float(s) for s in sigma]
    sq_sum: Optional[Array] = None
    for d in range(arr.ndim):
        cur = arr
        for ax in range(arr.ndim):
            k = _gaussian_kernel1d(sigmas[ax], order=1 if ax == d else 0, truncate=float(truncate))
            cur = _correlate1d_impl(cur, k, ax, mode, cval, is_conv=False)
        sq = cur * cur
        sq_sum = sq if sq_sum is None else (sq_sum + sq)
    assert sq_sum is not None
    return _return_like(sqrt(sq_sum), is_gpu)


def unsharp_mask(
    input: Any,
    radius: float = 1.0,
    amount: float = 1.0,
    *,
    mode: str = "reflect",
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """``scikit-image``-style unsharp masking on GPU: ``img + amount * (img - blur)``."""
    arr, is_gpu, _ = _resolve_input(input, device)
    blurred = gaussian_filter(arr, radius, mode=mode, device=arr.device)
    assert isinstance(blurred, Array)
    out = arr + (arr - blurred) * float(amount)
    return _return_like(out, is_gpu)


# ---------------------------------------------------------------------------
# Nonlinear, morphological & rank filters
# ---------------------------------------------------------------------------


def median_filter(
    input: Any,
    size: Union[int, Sequence[int]] = 3,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """2D (or batched) sliding-window median filter on GPU (supports windows up to 7x7)."""
    arr, is_gpu, dev = _resolve_input(input, device)
    arr, orig_shape, batch, H, W = _as_2d_or_batch(arr, "median_filter")
    kh, kw = _normalize_size_2d(size)
    if kh * kw > 49:
        raise ValueError(f"GPU median_filter supports windows up to 49 elements (got {kh}x{kw}={kh * kw})")
    out_buf = _alloc_out(dev, orig_shape, float32)
    n = arr.size
    if n > 0:
        kern = dev.cached_kernel(_FILTER_SHADER, entry="median_filter_2d_f32", num_buffers=4, push_bytes=48)
        push = _pack_nd_pc(n, outer=H, axis_len=W, inner=batch, k_h=kh, k_w=kw, mode=_mode_code(mode), cval=cval)
        kern.dispatch([arr.buffer, arr.buffer, arr.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return _return_like(Array(out_buf, orig_shape, dtype=float32), is_gpu)


def bilateral_filter(
    input: Any,
    sigma_color: float = 0.1,
    sigma_spatial: float = 1.5,
    *,
    radius: Optional[int] = None,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Edge-preserving 2D bilateral filter on GPU (``skimage.restoration.denoise_bilateral`` style)."""
    arr, is_gpu, dev = _resolve_input(input, device)
    arr, orig_shape, batch, H, W = _as_2d_or_batch(arr, "bilateral_filter")
    r = int(math.ceil(2.0 * float(sigma_spatial))) if radius is None else int(radius)
    if r < 1:
        raise ValueError(f"radius must be >= 1, got {r}")
    p0 = 2.0 * float(sigma_spatial) * float(sigma_spatial)
    p1 = 2.0 * float(sigma_color) * float(sigma_color)
    out_buf = _alloc_out(dev, orig_shape, float32)
    n = arr.size
    if n > 0:
        kern = dev.cached_kernel(_FILTER_SHADER, entry="bilateral_filter_2d_f32", num_buffers=4, push_bytes=48)
        push = _pack_nd_pc(
            n, outer=H, axis_len=W, inner=batch, k_h=r, k_w=r, mode=_mode_code(mode), cval=cval, p0=p0, p1=p1
        )
        kern.dispatch([arr.buffer, arr.buffer, arr.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return _return_like(Array(out_buf, orig_shape, dtype=float32), is_gpu)


def _rank_morph(arr: Array, size: Union[int, Sequence[int]], *, is_max: builtins.bool, mode: str, cval: float) -> Array:
    dev = arr.device
    arr, orig_shape, batch, H, W = _as_2d_or_batch(arr, "maximum_filter" if is_max else "minimum_filter")
    kh, kw = _normalize_size_2d(size)
    out_buf = _alloc_out(dev, orig_shape, float32)
    n = arr.size
    if n > 0:
        kern = dev.cached_kernel(_FILTER_SHADER, entry="rank_morph_2d_f32", num_buffers=4, push_bytes=48)
        flags = (_mode_code(mode) & 3) << 1
        push = _pack_nd_pc(
            n, outer=H, axis_len=W, inner=batch, k_h=kh, k_w=kw, mode=1 if is_max else 0, flags=flags, cval=cval
        )
        kern.dispatch([arr.buffer, arr.buffer, arr.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return Array(out_buf, orig_shape, dtype=float32)


def minimum_filter(
    input: Any,
    size: Union[int, Sequence[int]] = 3,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """2D greyscale minimum filter / erosion on GPU."""
    arr, is_gpu, _ = _resolve_input(input, device)
    return _return_like(_rank_morph(arr, size, is_max=False, mode=mode, cval=cval), is_gpu)


def maximum_filter(
    input: Any,
    size: Union[int, Sequence[int]] = 3,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """2D greyscale maximum filter / dilation on GPU."""
    arr, is_gpu, _ = _resolve_input(input, device)
    return _return_like(_rank_morph(arr, size, is_max=True, mode=mode, cval=cval), is_gpu)


grey_erosion = minimum_filter
grey_dilation = maximum_filter


def grey_opening(
    input: Any,
    size: Union[int, Sequence[int]] = 3,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """2D greyscale morphological opening (erosion followed by dilation)."""
    arr, is_gpu, _ = _resolve_input(input, device)
    er = _rank_morph(arr, size, is_max=False, mode=mode, cval=cval)
    return _return_like(_rank_morph(er, size, is_max=True, mode=mode, cval=cval), is_gpu)


def grey_closing(
    input: Any,
    size: Union[int, Sequence[int]] = 3,
    *,
    mode: str = "reflect",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """2D greyscale morphological closing (dilation followed by erosion)."""
    arr, is_gpu, _ = _resolve_input(input, device)
    dl = _rank_morph(arr, size, is_max=True, mode=mode, cval=cval)
    return _return_like(_rank_morph(dl, size, is_max=False, mode=mode, cval=cval), is_gpu)


# ---------------------------------------------------------------------------
# Coordinate warping: map_coordinates, affine_transform, shift, rotate, zoom
# ---------------------------------------------------------------------------


def map_coordinates(
    input: Any,
    coordinates: Sequence[Any],
    *,
    order: int = 1,
    mode: str = "constant",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Sample a 2D image at arbitrary fractional ``(y, x)`` coordinates on GPU (nearest or bilinear)."""
    if order not in (0, 1):
        raise ValueError(f"order must be 0 (nearest) or 1 (bilinear), got {order}")
    arr, is_gpu, dev = _resolve_input(input, device)
    if arr.ndim != 2:
        raise ValueError(f"map_coordinates expects a 2D input image (got shape {arr.shape})")
    if len(coordinates) != 2:
        raise ValueError(f"Expected 2 coordinate arrays (y, x), got {len(coordinates)}")
    cy = (
        coordinates[0].astype(float32)
        if isinstance(coordinates[0], Array)
        else asarray(np.asarray(coordinates[0], dtype=np.float32), dtype=float32, device=dev)
    )
    cx = (
        coordinates[1].astype(float32)
        if isinstance(coordinates[1], Array)
        else asarray(np.asarray(coordinates[1], dtype=np.float32), dtype=float32, device=dev)
    )
    if cy.shape != cx.shape:
        raise ValueError(f"Coordinate shapes must match: {cy.shape} vs {cx.shape}")
    H, W = arr.shape
    out_shape = cy.shape
    n = cy.size
    out_buf = _alloc_out(dev, out_shape, float32)
    if n > 0:
        cy = cy.contiguous()
        cx = cx.contiguous()
        kern = dev.cached_kernel(_FILTER_SHADER, entry="map_coordinates_2d_f32", num_buffers=4, push_bytes=48)
        push = _pack_nd_pc(n, outer=H, axis_len=W, k_w=int(order), mode=_mode_code(mode), cval=cval)
        kern.dispatch([arr.buffer, cy.buffer, cx.buffer, out_buf], ((n + 255) // 256, 1, 1), push=push)
    return _return_like(Array(out_buf, out_shape, dtype=float32), is_gpu)


def affine_transform(
    input: Any,
    matrix: Any,
    offset: Sequence[float] = (0.0, 0.0),
    output_shape: Optional[Tuple[int, int]] = None,
    *,
    order: int = 1,
    mode: str = "constant",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Apply a 2D affine transform ``in_coord = matrix @ out_coord + offset`` on GPU."""
    arr, is_gpu, dev = _resolve_input(input, device)
    if arr.ndim != 2:
        raise ValueError(f"affine_transform expects a 2D array (got shape {arr.shape})")
    mat = np.asarray(matrix, dtype=np.float32)
    if mat.shape != (2, 2):
        raise ValueError(f"matrix must have shape (2, 2), got {mat.shape}")
    oy, ox = float(offset[0]), float(offset[1])
    oh, ow = arr.shape if output_shape is None else (int(output_shape[0]), int(output_shape[1]))
    ys = arange(0, oh, dtype=float32, device=dev)
    xs = arange(0, ow, dtype=float32, device=dev)
    gy, gx = meshgrid(ys, xs, indexing="ij")
    in_y = gy * float(mat[0, 0]) + gx * float(mat[0, 1]) + oy
    in_x = gy * float(mat[1, 0]) + gx * float(mat[1, 1]) + ox
    out = map_coordinates(arr, (in_y, in_x), order=order, mode=mode, cval=cval, device=dev)
    assert isinstance(out, Array)
    return _return_like(out, is_gpu)


def shift(
    input: Any,
    shift_amount: Union[float, Sequence[float]],
    *,
    order: int = 1,
    mode: str = "constant",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Shift a 2D image on GPU."""
    sy, sx = _normalize_pair(shift_amount)
    return affine_transform(
        input,
        np.eye(2, dtype=np.float32),
        offset=(-sy, -sx),
        order=order,
        mode=mode,
        cval=cval,
        device=device,
    )


def rotate(
    input: Any,
    angle: float,
    *,
    order: int = 1,
    mode: str = "constant",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Rotate a 2D image around its center by ``angle`` degrees counter-clockwise on GPU."""
    arr, is_gpu, dev = _resolve_input(input, device)
    H, W = arr.shape
    rad = math.radians(float(angle))
    c, s = math.cos(rad), math.sin(rad)
    # Matches scipy.ndimage.rotate inverse mapping (CCW positive angle).
    mat = np.array([[c, s], [-s, c]], dtype=np.float32)
    cy = 0.5 * (H - 1)
    cx = 0.5 * (W - 1)
    off = (cy - (mat[0, 0] * cy + mat[0, 1] * cx), cx - (mat[1, 0] * cy + mat[1, 1] * cx))
    out = affine_transform(arr, mat, offset=off, order=order, mode=mode, cval=cval, device=dev)
    assert isinstance(out, Array)
    return _return_like(out, is_gpu)


def zoom(
    input: Any,
    zoom_factor: Union[float, Sequence[float]],
    *,
    order: int = 1,
    mode: str = "nearest",
    cval: float = 0.0,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Rescale a 2D image by ``zoom_factor`` on GPU."""
    arr, is_gpu, dev = _resolve_input(input, device)
    if arr.ndim != 2:
        raise ValueError(f"zoom expects a 2D array (got shape {arr.shape})")
    zy, zx = _normalize_pair(zoom_factor)
    if zy <= 0.0 or zx <= 0.0:
        raise ValueError(f"zoom factor must be > 0, got {zoom_factor!r}")
    H, W = arr.shape
    oh = builtins.max(1, int(round(H * zy)))
    ow = builtins.max(1, int(round(W * zx)))
    scale_y = float(H - 1) / float(builtins.max(oh - 1, 1)) if oh > 1 else 0.0
    scale_x = float(W - 1) / float(builtins.max(ow - 1, 1)) if ow > 1 else 0.0
    out = affine_transform(
        arr,
        np.array([[scale_y, 0.0], [0.0, scale_x]], dtype=np.float32),
        offset=(0.0, 0.0),
        output_shape=(oh, ow),
        order=order,
        mode=mode,
        cval=cval,
        device=dev,
    )
    assert isinstance(out, Array)
    return _return_like(out, is_gpu)


def resize(
    input: Any,
    output_shape: Tuple[int, int],
    *,
    order: int = 1,
    mode: str = "nearest",
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Resize a 2D image to ``output_shape=(H_out, W_out)`` on GPU."""
    arr, is_gpu, dev = _resolve_input(input, device)
    if arr.ndim != 2:
        raise ValueError(f"resize expects a 2D array (got shape {arr.shape})")
    H, W = arr.shape
    oh, ow = int(output_shape[0]), int(output_shape[1])
    if oh < 1 or ow < 1:
        raise ValueError(f"output_shape entries must be >= 1, got {output_shape!r}")
    scale_y = float(H - 1) / float(builtins.max(oh - 1, 1)) if oh > 1 else 0.0
    scale_x = float(W - 1) / float(builtins.max(ow - 1, 1)) if ow > 1 else 0.0
    out = affine_transform(
        arr,
        np.array([[scale_y, 0.0], [0.0, scale_x]], dtype=np.float32),
        offset=(0.0, 0.0),
        output_shape=(oh, ow),
        order=order,
        mode=mode,
        device=dev,
    )
    assert isinstance(out, Array)
    return _return_like(out, is_gpu)


# ---------------------------------------------------------------------------
# Thresholding & peak detection (skimage pattern-finding helpers)
# ---------------------------------------------------------------------------


def threshold_otsu(
    image: Any,
    nbins: int = 256,
    *,
    device: Optional[Device] = None,
) -> float:
    """Compute Otsu's global threshold using GPU ``pahoe.histogram``."""
    arr, _, _ = _resolve_input(image, device)
    hist_gpu, edges_gpu = histogram(arr, bins=int(nbins))
    counts = hist_gpu.to_numpy().astype(np.float64)
    edges = edges_gpu.to_numpy().astype(np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    if counts.sum() == 0.0:
        return float(centers[0]) if centers.size else 0.0
    w1 = np.cumsum(counts)
    w2 = np.cumsum(counts[::-1])[::-1]
    mean1 = np.cumsum(counts * centers) / np.maximum(w1, 1e-12)
    mean2 = (np.cumsum((counts * centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    # Between-class variance
    var12 = w1[:-1] * w2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    idx = int(np.argmax(var12))
    return float(centers[idx])


def peak_local_max(
    image: Any,
    min_distance: int = 1,
    *,
    threshold_abs: Optional[float] = None,
    device: Optional[Device] = None,
) -> Union[Array, np.ndarray]:
    """Find 2D local maxima coordinates ``(K, 2)`` on GPU via ``maximum_filter`` + ``argwhere``."""
    if min_distance < 1:
        raise ValueError(f"min_distance must be >= 1, got {min_distance}")
    arr, is_gpu, dev = _resolve_input(image, device)
    if arr.ndim != 2:
        raise ValueError(f"peak_local_max expects a 2D array (got shape {arr.shape})")
    size = 2 * int(min_distance) + 1
    mx = _rank_morph(arr, size, is_max=True, mode="nearest", cval=0.0)
    mask = arr == mx
    if threshold_abs is not None:
        mask = mask & (arr >= float(threshold_abs))
    coords = argwhere(mask)
    return _return_like(coords, is_gpu)


__all__ = [
    "affine_transform",
    "bilateral_filter",
    "convolve",
    "convolve1d",
    "correlate",
    "correlate1d",
    "gaussian_filter",
    "gaussian_filter1d",
    "gaussian_gradient_magnitude",
    "gaussian_laplace",
    "grey_closing",
    "grey_dilation",
    "grey_erosion",
    "grey_opening",
    "laplace",
    "map_coordinates",
    "maximum_filter",
    "median_filter",
    "minimum_filter",
    "peak_local_max",
    "prewitt",
    "resize",
    "rotate",
    "scharr",
    "shift",
    "sobel",
    "threshold_otsu",
    "uniform_filter",
    "uniform_filter1d",
    "unsharp_mask",
    "zoom",
]
