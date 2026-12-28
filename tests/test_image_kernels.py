"""Tests for the M1 image/sampler kernel ABI (``Texture2D``/``RWTexture2D``/``SamplerState``)."""

from __future__ import annotations

import gc

import numpy as np
import pahoe
import pytest

pytestmark = pytest.mark.vulkan

_ALL_USAGE = ("transfer_src", "transfer_dst", "sampled", "storage")


@pytest.fixture(scope="module")
def dev():
    with pahoe.Device(0) as d:
        yield d


def _require_image_support(device):
    caps = device.external_memory_caps()
    if not (caps.get("has_vkinterop") and caps.get("external_memory_fd")):
        pytest.skip("External image handles require VK_KHR_external_memory_fd + vkinterop")


def _create_compute_image(device, width, height, format="rgba32f", usage=_ALL_USAGE, **kwargs):
    if kwargs:
        return device.create_image(width, height, format=format, usage=usage, **kwargs)
    for tiling, handle_type in (("auto", "auto"), ("linear", "opaque_fd"), ("optimal", "opaque_fd")):
        if device.image_capabilities(
            width=width,
            height=height,
            format=format,
            usage=usage,
            tiling=tiling,
            handle_type=handle_type,
        ).supported:
            return device.create_image(
                width,
                height,
                format=format,
                usage=usage,
                tiling=tiling,
                handle_type=handle_type,
            )
    pytest.skip(f"No external image configuration supports format={format} usage={usage}")


def test_kernel_image_copy_sampled_storage_roundtrip(dev):
    _require_image_support(dev)
    kernel = pahoe.compile_kernel(
        """
[[vk::binding(0,0)]] Texture2D<float4> tex;
[[vk::binding(1,0)]] SamplerState samp;
[[vk::binding(2,0)]] RWTexture2D<float4> outTex;
[shader("compute")] [numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 8 || tid.y >= 8) return;
    float2 uv = (float2(tid.xy) + 0.5) / 8.0;
    outTex[tid.xy] = tex.SampleLevel(samp, uv, 0);
}
""",
        entry="main",
        device=dev,
        use_cache=False,
    )
    rng = np.random.default_rng(11)
    pixels = rng.integers(0, 256, size=(8, 8, 4), dtype=np.uint8)
    src = _create_compute_image(dev, 8, 8, "rgba8", usage=("transfer_src", "transfer_dst", "sampled"))
    dst = _create_compute_image(dev, 8, 8, "rgba32f", usage=("transfer_src", "transfer_dst", "storage"))
    sampler = dev.create_sampler(mag_filter="nearest", min_filter="nearest", address_u="clamp_to_edge")
    try:
        assert "image<float4>" in kernel.describe()
        assert "sampler[" in kernel.describe()
        src.from_numpy(pixels)
        kernel(tex=src, samp=sampler, outTex=dst)
        dev.sync()
        out = dst.to_numpy()
        expected = pixels.astype(np.float32) / 255.0
        np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)
        summary = kernel.summary()
        assert "Images" in summary and "Samplers" in summary
    finally:
        kernel.close()
        src.close()
        dst.close()
        sampler.close()


def test_kernel_nv12_plane_views_and_image_plane(dev):
    _require_image_support(dev)
    kernel = pahoe.compile_kernel(
        """
[[vk::binding(0,0)]] Texture2D<float> yTex;
[[vk::binding(1,0)]] Texture2D<float2> uvTex;
[[vk::binding(2,0)]] RWTexture2D<float4> outTex;
[shader("compute")] [numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 8 || tid.y >= 8) return;
    float y = yTex[tid.xy];
    float2 uv = uvTex[tid.xy >> 1];
    outTex[tid.xy] = float4(y, uv.x, uv.y, 1.0);
}
""",
        entry="main",
        device=dev,
        use_cache=False,
    )
    y = (np.arange(64, dtype=np.uint8).reshape(8, 8) * 3).astype(np.uint8)
    uv = (np.arange(32, dtype=np.uint8).reshape(4, 4, 2) * 5).astype(np.uint8)
    nv12 = _create_compute_image(
        dev, 8, 8, "nv12", usage=("transfer_src", "transfer_dst", "sampled")
    )
    dst = _create_compute_image(dev, 8, 8, "rgba32f", usage=("transfer_src", "transfer_dst", "storage"))
    try:
        assert nv12.plane_count == 2
        assert isinstance(nv12.plane(0), pahoe.ImagePlane)
        assert nv12.plane(1).plane == 1
        with pytest.raises(ValueError, match="out of range"):
            nv12.plane(2)
        nv12.from_arrays([pahoe.asarray(y, device=dev), pahoe.asarray(uv, device=dev)])
        kernel(yTex=nv12, uvTex=nv12.plane(1), outTex=dst)
        dev.sync()
        out = dst.to_numpy()
        exp = np.zeros((8, 8, 4), dtype=np.float32)
        exp[:, :, 0] = y.astype(np.float32) / 255.0
        exp[:, :, 1] = np.repeat(uv[:, :, 0], 2, axis=0).repeat(2, axis=1) / 255.0
        exp[:, :, 2] = np.repeat(uv[:, :, 1], 2, axis=0).repeat(2, axis=1) / 255.0
        exp[:, :, 3] = 1.0
        np.testing.assert_allclose(out, exp, rtol=1e-5, atol=1e-5)
    finally:
        kernel.close()
        nv12.close()
        dst.close()


def test_kernel_storage_r32f_and_auto_grid(dev):
    _require_image_support(dev)
    kernel = pahoe.compile_kernel(
        """
[[vk::binding(0,0)]] RWTexture2D<float> outTex;
[shader("compute")] [numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 8 || tid.y >= 8) return;
    outTex[tid.xy] = float(tid.x + tid.y * 8);
}
""",
        entry="main",
        device=dev,
        use_cache=False,
    )
    out = _create_compute_image(dev, 8, 8, "r32f", usage=("transfer_src", "transfer_dst", "storage"))
    try:
        kernel(outTex=out)  # grid inferred from the writable storage image
        dev.sync()
        expected = np.arange(64, dtype=np.float32).reshape(8, 8)
        np.testing.assert_allclose(out.to_numpy(), expected)
    finally:
        kernel.close()
        out.close()


def test_kernel_mixed_buffers_images_sampler_and_push_autofill(dev):
    _require_image_support(dev)
    kernel = pahoe.compile_kernel(
        """
[[vk::binding(0,0)]] StructuredBuffer<float> bias;
[[vk::binding(1,0)]] Texture2D<float4> tex;
[[vk::binding(2,0)]] SamplerState samp;
[[vk::binding(3,0)]] RWTexture2D<float4> outTex;
struct PC { uint width; uint height; uint n; float gain; };
[[vk::push_constant]] ConstantBuffer<PC> pc;
[shader("compute")] [numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    float2 uv = (float2(tid.xy) + 0.5) / float2(pc.width, pc.height);
    outTex[tid.xy] = tex.SampleLevel(samp, uv, 0) * pc.gain + bias[tid.x] + float(pc.n) * 1e-6;
}
""",
        entry="main",
        device=dev,
        use_cache=False,
    )
    rng = np.random.default_rng(12)
    pixels = rng.integers(0, 256, size=(8, 8, 4), dtype=np.uint8)
    bias = np.arange(8, dtype=np.float32) * 0.01
    src = _create_compute_image(dev, 8, 8, "rgba8", usage=("transfer_src", "transfer_dst", "sampled"))
    dst = _create_compute_image(dev, 8, 8, "rgba32f", usage=("transfer_src", "transfer_dst", "storage"))
    sampler = dev.create_sampler(mag_filter="nearest", min_filter="nearest")
    bias_arr = pahoe.asarray(bias, device=dev)
    try:
        src.from_numpy(pixels)
        kernel(bias=bias_arr, tex=src, samp=sampler, outTex=dst, gain=np.float32(2.0))
        dev.sync()
        expected = (pixels.astype(np.float32) / 255.0) * 2.0 + bias[None, :, None] + np.float32(64 * 1e-6)
        np.testing.assert_allclose(dst.to_numpy(), expected, rtol=1e-5, atol=2e-4)
    finally:
        kernel.close()
        src.close()
        dst.close()
        sampler.close()
        bias_arr.buffer.close()


def test_kernel_unused_resources_can_be_omitted(dev):
    _require_image_support(dev)
    kernel = pahoe.compile_kernel(
        """
[[vk::binding(0,0)]] Texture2D<float4> unusedTex;
[[vk::binding(1,0)]] SamplerState unusedSamp;
[[vk::binding(2,0)]] StructuredBuffer<float> unusedBuf;
[[vk::binding(3,0)]] RWTexture2D<float> outTex;
[shader("compute")] [numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 8 || tid.y >= 8) return;
    outTex[tid.xy] = 1.0;
}
""",
        entry="main",
        device=dev,
        use_cache=False,
    )
    out = _create_compute_image(dev, 8, 8, "r32f", usage=("transfer_src", "transfer_dst", "storage"))
    try:
        desc = kernel.describe()
        assert "unusedTex" in desc and "(unused)" in desc
        assert "unusedSamp" in desc and "unusedBuf" in desc
        kernel(outTex=out)
        dev.sync()
        np.testing.assert_allclose(out.to_numpy(), 1.0)
    finally:
        kernel.close()
        out.close()


def test_kernel_chained_image_dispatches_same_batch(dev):
    _require_image_support(dev)
    write_kernel = pahoe.compile_kernel(
        """
[[vk::binding(0,0)]] RWTexture2D<float> outTex;
[shader("compute")] [numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 8 || tid.y >= 8) return;
    outTex[tid.xy] = float(tid.x + tid.y * 8) * 0.5;
}
""",
        entry="main",
        device=dev,
        use_cache=False,
    )
    read_kernel = pahoe.compile_kernel(
        """
[[vk::binding(0,0)]] Texture2D<float> tex;
[[vk::binding(1,0)]] RWTexture2D<float> outTex;
[shader("compute")] [numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 8 || tid.y >= 8) return;
    outTex[tid.xy] = tex[tid.xy] + 1.0;
}
""",
        entry="main",
        device=dev,
        use_cache=False,
    )
    a = _create_compute_image(dev, 8, 8, "r32f", usage=_ALL_USAGE)
    b = _create_compute_image(dev, 8, 8, "r32f", usage=_ALL_USAGE)
    try:
        write_kernel(outTex=a)
        dev.reset_stats()
        read_kernel(tex=a, outTex=b)
        assert dev.stats().downloads == 0
        dev.sync()
        expected = np.arange(64, dtype=np.float32).reshape(8, 8) * 0.5 + 1.0
        np.testing.assert_allclose(b.to_numpy(), expected, rtol=1e-6, atol=1e-6)
    finally:
        write_kernel.close()
        read_kernel.close()
        a.close()
        b.close()


def test_kernel_external_image_import_zero_copy_compute(dev):
    _require_image_support(dev)
    kernel = pahoe.compile_kernel(
        """
[[vk::binding(0,0)]] Texture2D<float4> tex;
[[vk::binding(1,0)]] RWTexture2D<float4> outTex;
[shader("compute")] [numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 8 || tid.y >= 8) return;
    outTex[tid.xy] = tex[tid.xy] * 0.5 + float4(0.25, 0.0, 0.0, 0.0);
}
""",
        entry="main",
        device=dev,
        use_cache=False,
    )
    rng = np.random.default_rng(13)
    pixels = rng.integers(0, 256, size=(8, 8, 4), dtype=np.uint8)
    shared = _create_compute_image(dev, 8, 8, "rgba8", usage=_ALL_USAGE)
    shared.from_numpy(pixels)
    with pahoe.Device(0) as dev_b:
        handle = shared.export_image()
        try:
            imported = dev_b.import_image(handle)
        finally:
            handle.close()
        dst = _create_compute_image(dev_b, 8, 8, "rgba32f", usage=("transfer_src", "transfer_dst", "storage"))
        try:
            # Imported sampled image + storage output dispatched on the second logical device.
            src_kernel = pahoe.compile_kernel(
                """
[[vk::binding(0,0)]] Texture2D<float4> tex;
[[vk::binding(1,0)]] RWTexture2D<float4> outTex;
[shader("compute")] [numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 8 || tid.y >= 8) return;
    outTex[tid.xy] = tex[tid.xy] * 0.5 + float4(0.25, 0.0, 0.0, 0.0);
}
""",
                entry="main",
                device=dev_b,
                use_cache=False,
            )
            try:
                src_kernel(tex=imported, outTex=dst)
                dev_b.sync()
                expected = (pixels.astype(np.float32) / 255.0) * 0.5 + np.array(
                    [0.25, 0.0, 0.0, 0.0], dtype=np.float32
                )
                np.testing.assert_allclose(dst.to_numpy(), expected, rtol=1e-5, atol=1e-5)
            finally:
                src_kernel.close()
        finally:
            imported.close()
            dst.close()
    kernel.close()
    shared.close()


def test_kernel_and_sampler_validation_errors(dev):
    _require_image_support(dev)
    kernel = pahoe.compile_kernel(
        """
[[vk::binding(0,0)]] Texture2D<float4> tex;
[[vk::binding(1,0)]] SamplerState samp;
[[vk::binding(2,0)]] RWTexture2D<float4> outTex;
[shader("compute")] [numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 8 || tid.y >= 8) return;
    outTex[tid.xy] = tex.SampleLevel(samp, (float2(tid.xy) + 0.5) / 8.0, 0);
}
""",
        entry="main",
        device=dev,
        use_cache=False,
    )
    src_ok = _create_compute_image(dev, 8, 8, "rgba32f", usage=_ALL_USAGE)
    dst_ok = _create_compute_image(dev, 8, 8, "rgba32f", usage=_ALL_USAGE)
    sampler = dev.create_sampler()
    try:
        # Missing usage, wrong types, missing kwargs and closed resources.
        no_sampled = _create_compute_image(dev, 8, 8, "rgba32f", usage=("transfer_src", "transfer_dst"))
        with pytest.raises(ValueError, match="lacks 'sampled' usage"):
            kernel(tex=no_sampled, samp=sampler, outTex=dst_ok)
        no_sampled.close()
        no_storage = _create_compute_image(dev, 8, 8, "rgba32f", usage=("transfer_src", "transfer_dst", "sampled"))
        with pytest.raises(ValueError, match="lacks 'storage' usage"):
            kernel(tex=src_ok, samp=sampler, outTex=no_storage)
        no_storage.close()
        with pytest.raises(KeyError, match="Missing required image argument 'tex'"):
            kernel(samp=sampler, outTex=dst_ok)
        with pytest.raises(KeyError, match="Missing required sampler argument 'samp'"):
            kernel(tex=src_ok, outTex=dst_ok)
        with pytest.raises(TypeError, match="expects a pahoe.Image"):
            kernel(tex=dst_ok.to_array(), samp=sampler, outTex=dst_ok)
        with pytest.raises(TypeError, match="expects a pahoe.Sampler"):
            kernel(tex=src_ok, samp=object(), outTex=dst_ok)
        with pytest.raises(TypeError, match="Unexpected keyword argument"):
            kernel(tex=src_ok, samp=sampler, outTex=dst_ok, bogus=1)
        with pytest.raises(ValueError, match="plane 4 is out of range"):
            kernel(tex=pahoe.ImagePlane(src_ok, 4), samp=sampler, outTex=dst_ok)
        with pytest.raises(ValueError, match="plane 4 is out of range"):
            kernel(tex=src_ok, samp=sampler, outTex=pahoe.ImagePlane(dst_ok, 4))
        closed_img = _create_compute_image(dev, 8, 8, "rgba32f", usage=_ALL_USAGE)
        closed_img.close()
        with pytest.raises(RuntimeError, match="is closed"):
            kernel(tex=closed_img, samp=sampler, outTex=dst_ok)
        closed_samp = dev.create_sampler()
        closed_samp.close()
        with pytest.raises(RuntimeError, match="is closed"):
            kernel(tex=src_ok, samp=closed_samp, outTex=dst_ok)

        # Cross-device resources.
        with pahoe.Device(0) as dev_b:
            other_img = _create_compute_image(dev_b, 8, 8, "rgba32f", usage=_ALL_USAGE)
            other_samp = dev_b.create_sampler()
            try:
                with pytest.raises(ValueError, match="different Device"):
                    kernel(tex=other_img, samp=sampler, outTex=dst_ok)
                with pytest.raises(ValueError, match="different Device"):
                    kernel(tex=src_ok, samp=other_samp, outTex=dst_ok)
            finally:
                other_img.close()
                other_samp.close()

        # Storage binding rejects NV12 (multi-planar) images (storage usage is unsupported on NV12).
        nv12 = _create_compute_image(
            dev, 8, 8, "nv12", usage=("transfer_src", "transfer_dst", "sampled")
        )
        try:
            with pytest.raises(ValueError, match="lacks 'storage' usage|NV12|multi-planar"):
                kernel(tex=src_ok, samp=sampler, outTex=nv12)
        finally:
            nv12.close()

        # Versioned kernels cannot use legacy positional dispatch().
        with pytest.raises(RuntimeError, match="M1 image/sampler resources"):
            kernel.dispatch([], (1, 1, 1))
    finally:
        kernel.close()
        src_ok.close()
        dst_ok.close()
        sampler.close()

    # Unsupported shader declarations fail loudly at compile time.
    with pytest.raises(ValueError, match="unsupported descriptor resource"):
        pahoe.compile_kernel(
            """
Texture2D<float4> texs[2];
RWTexture2D<float4> outTex;
[shader("compute")] [numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) { outTex[tid.xy] = texs[0][tid.xy]; }
""",
            entry="main",
            device=dev,
            use_cache=False,
        )
    with pytest.raises(ValueError, match="combined Sampler2D"):
        pahoe.compile_kernel(
            """
Sampler2D s2d;
RWTexture2D<float4> outTex;
[shader("compute")] [numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) { outTex[tid.xy] = s2d.SampleLevel(float2(tid.xy)/8.0, 0); }
""",
            entry="main",
            device=dev,
            use_cache=False,
        )
    with pytest.raises(ValueError, match="shape='3d'|unsupported descriptor resource"):
        pahoe.compile_kernel(
            """
Texture3D<float4> tex;
RWTexture2D<float4> outTex;
[shader("compute")] [numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) { outTex[tid.xy] = tex[tid]; }
""",
            entry="main",
            device=dev,
            use_cache=False,
        )


def test_kernel_slang_kernel_cache_and_sampler_lifecycle(dev):
    _require_image_support(dev)
    source = """
[[vk::binding(0,0)]] RWTexture2D<float> outTex;
[shader("compute")] [numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= 8 || tid.y >= 8) return;
    outTex[tid.xy] = 2.0;
}
"""
    k1 = pahoe.slang_kernel(source=source, entry="main", device=dev)
    k2 = pahoe.slang_kernel(source=source, entry="main", device=dev)
    assert k1 is k2
    out = _create_compute_image(dev, 8, 8, "r32f", usage=("transfer_src", "transfer_dst", "storage"))
    try:
        k1(outTex=out)
        dev.sync()
        np.testing.assert_allclose(out.to_numpy(), 2.0)
    finally:
        k1.close()
        out.close()

    with pytest.raises(ValueError, match="Unsupported sampler mag_filter"):
        dev.create_sampler(mag_filter="cubic")
    with pytest.raises(ValueError, match="Unsupported sampler address_u"):
        dev.create_sampler(address_u="reflect")
    with pytest.raises(ValueError, match="LOD range"):
        dev.create_sampler(min_lod=2.0, max_lod=1.0)
    with pytest.raises(ValueError, match="max_anisotropy"):
        dev.create_sampler(anisotropy=True, max_anisotropy=0.0)
    sampler = dev.create_sampler(mag_filter="linear", address_u="repeat", max_lod=0.0)
    assert "Sampler" in sampler.summary()
    assert "mag='linear'" in repr(sampler)
    sampler.close()
    assert sampler._ptr == 0
    sampler.close()

    with pahoe.Device(0) as temp_dev:
        live = temp_dev.create_sampler()
        assert live._ptr != 0
        temp_dev.close()
        assert live._ptr == 0
        assert "closed" in live.summary()
    gc.collect()
