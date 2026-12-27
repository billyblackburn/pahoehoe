"""Tests for in-process Slang runtime compilation, reflection, %%slang magic, and live renderer."""

from __future__ import annotations

import numpy as np
import pahoe
import pytest
from pahoe.magic import slang_cell_magic

pytestmark = pytest.mark.vulkan

_SCALE_BIAS_SLANG = """
[[vk::binding(0, 0)]] StructuredBuffer<float> x_buf;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out_buf;

struct Params {
    uint n;
    float scale;
    float bias;
};

[[vk::push_constant]]
ConstantBuffer<Params> pc;

[shader("compute")]
[numthreads(128, 1, 1)]
void scale_bias(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.n) return;
    out_buf[tid.x] = x_buf[tid.x] * pc.scale + pc.bias;
}
"""


def test_inprocess_compile_and_reflection():
    assert pahoe.is_inprocess_slang_available()
    r = pahoe.compile_source_inprocess(_SCALE_BIAS_SLANG, entry="scale_bias", module_name="scale_bias_mod")
    assert r.ok is True
    assert len(r.spv) > 0 and len(r.spv) % 4 == 0
    assert r.reflection is not None
    refl = r.reflection
    assert refl.threadgroup == (128, 1, 1)
    assert [(b.name, b.binding, b.writable) for b in refl.buffers] == [
        ("x_buf", 0, False),
        ("out_buf", 1, True),
    ]
    assert refl.push_bytes == 12
    assert [(f.name, f.dtype, f.offset) for f in refl.push_fields] == [
        ("n", "uint32", 0),
        ("scale", "float32", 4),
        ("bias", "float32", 8),
    ]


def test_inprocess_compile_diagnostics_on_error():
    bad = "void broken( { not valid slang"
    r = pahoe.compile_source_inprocess(bad, entry="broken", module_name="bad_mod")
    assert r.ok is False
    assert r.spv == b""
    assert len(r.diagnostics) > 0


def test_reflected_keyword_dispatch_and_cell_magic():
    rng = np.random.default_rng(3)
    n = 1024
    x = rng.normal(size=n).astype(np.float32)

    with pahoe.Device(0) as dev:
        user_ns = {"dev": dev}
        kern = slang_cell_magic("scale_bias_k --entry scale_bias --device dev", _SCALE_BIAS_SLANG, user_ns)
        assert user_ns["scale_bias_k"] is kern

        bx = dev.from_numpy(x)
        bout = dev.buffer((n,), np.float32)
        kern(grid=((n + 127) // 128, 1, 1), x_buf=bx, out_buf=bout, n=n, scale=2.5, bias=-1.25)
        got = bout.to_numpy()

    np.testing.assert_allclose(got, x * 2.5 - 1.25, rtol=1e-5, atol=1e-5)


def test_live_editor_all_presets_and_slider_hints():
    hints = pahoe.parse_slider_hints(pahoe.DEFAULT_LIVE_SHADER)
    assert hints["freq"] == (0.5, 10.0, 4.0)
    assert hints["swirl"] == (-6.0, 6.0, 2.4)

    with pahoe.Device(0) as dev:
        for name, src in pahoe.SHADER_PRESETS.items():
            rgba, info = pahoe.render_shader_rgba(dev, src, width=256, height=192)
            assert rgba.shape == (192, 256, 4), name
            assert rgba.dtype == np.uint8, name
            assert rgba[..., 3].min() == 255, name
            assert int(rgba[..., :3].max()) > 160, name
            assert info["threadgroup"] == (16, 16, 1), name
            assert "time" in [f[0] for f in info["push_fields"]], name


def test_compile_kernel_auto_grid_1d_and_2d():
    rng = np.random.default_rng(12)
    with pahoe.Device(0) as dev:
        saxpy_src = """
        [[vk::binding(0, 0)]] StructuredBuffer<float> x;
        [[vk::binding(1, 0)]] StructuredBuffer<float> y;
        [[vk::binding(2, 0)]] RWStructuredBuffer<float> out;
        struct P { uint n; float a; };
        [[vk::push_constant]] ConstantBuffer<P> pc;

        [shader("compute")] [numthreads(256, 1, 1)]
        void my_saxpy(uint3 tid : SV_DispatchThreadID) {
            if (tid.x < pc.n) out[tid.x] = pc.a * x[tid.x] + y[tid.x];
        }
        """
        k1 = pahoe.compile_kernel(saxpy_src, device=dev)
        assert pahoe.compile_kernel(saxpy_src, device=dev) is k1

        x_np = rng.normal(size=1000).astype(np.float32)
        y_np = rng.normal(size=1000).astype(np.float32)
        out = pahoe.zeros((1000,), device=dev)
        k1(x=pahoe.asarray(x_np, device=dev), y=pahoe.asarray(y_np, device=dev), out=out, a=2.5)
        np.testing.assert_allclose(out.to_numpy(), 2.5 * x_np + y_np, rtol=1e-5, atol=1e-5)

        img_src = """
        [[vk::binding(0, 0)]] StructuredBuffer<float> src;
        [[vk::binding(1, 0)]] RWStructuredBuffer<float> dst;
        struct P { uint width; uint height; float gain; };
        [[vk::push_constant]] ConstantBuffer<P> pc;

        [shader("compute")] [numthreads(16, 16, 1)]
        void scale_2d(uint3 tid : SV_DispatchThreadID) {
            if (tid.x < pc.width && tid.y < pc.height) {
                uint idx = tid.y * pc.width + tid.x;
                dst[idx] = src[idx] * pc.gain + 1.0f;
            }
        }
        """
        k2 = pahoe.compile_kernel(img_src, device=dev)
        m_np = rng.normal(size=(37, 53)).astype(np.float32)
        dst = pahoe.zeros((37, 53), device=dev)
        k2(src=pahoe.asarray(m_np, device=dev), dst=dst, gain=-3.0)
        np.testing.assert_allclose(dst.to_numpy(), m_np * -3.0 + 1.0, rtol=1e-5, atol=1e-5)


def test_runtime_safety_validation_and_pool_trim():
    import pytest

    assert pahoe.Device.count() >= 1
    with pahoe.Device(0) as dev:
        src = """
        [[vk::binding(0, 0)]] RWStructuredBuffer<float> out;
        struct P { uint n; float gain; };
        [[vk::push_constant]] ConstantBuffer<P> pc;
        [shader("compute")] [numthreads(64, 1, 1)]
        void fill_gain(uint3 tid : SV_DispatchThreadID) {
            if (tid.x < pc.n) out[tid.x] = pc.gain;
        }
        """
        k = pahoe.compile_kernel(src, device=dev)
        out = pahoe.zeros((16,), device=dev)

        # Typo'd keyword argument must raise TypeError
        with pytest.raises(TypeError, match="Unexpected keyword"):
            k(out=out, gain=1.0, typo_arg=2.0)

        # Missing required push constant must raise KeyError
        with pytest.raises(KeyError, match="gain"):
            k(out=out)

        # Non-contiguous binding ABI must raise ValueError at load time
        bad_abi_src = """
        [[vk::binding(1, 0)]] RWStructuredBuffer<float> out;
        [shader("compute")] [numthreads(1, 1, 1)]
        void bad_abi(uint3 tid : SV_DispatchThreadID) { out[0] = 1.0f; }
        """
        with pytest.raises(ValueError, match="strict pahoehoe ABI"):
            dev.load_slang_source(bad_abi_src, entry="bad_abi", module_name="bad_abi_mod")

        # Closed buffer dispatch must raise RuntimeError
        buf = dev.buffer((16,), np.float32)
        buf.close()
        with pytest.raises(RuntimeError, match="closed"):
            k(out=buf, gain=1.0)

        dev.trim_pool()

        # Self-describing kernel signature & testing helpers
        desc = k.describe()
        assert "fill_gain(" in desc
        assert "out: rw[0]" in desc
        assert "n: uint32=auto" in desc
        assert "numthreads(64, 1, 1)" in desc

        out2 = pahoe.zeros((16,), device=dev)
        got = pahoe.testing.dispatch_and_download(k, out=out2, gain=4.5)
        pahoe.testing.assert_allclose(got, np.full((16,), 4.5, np.float32))

        # Actionable entry-point listing when requested entry name does not exist
        bad_ep = pahoe.compile_source_inprocess(src, entry="does_not_exist", module_name="bad_ep_mod")
        assert not bad_ep.ok
        assert "fill_gain" in bad_ep.diagnostics


def test_runtime_generic_specialization_types_and_values():
    generic_src = """
    [[vk::binding(0, 0)]] StructuredBuffer<float> x_in;
    [[vk::binding(1, 0)]] RWStructuredBuffer<float> y_out;
    struct Params { uint n; };
    [[vk::push_constant]] ConstantBuffer<Params> pc;

    interface IUnaryOp {
        static float apply(float x);
    }
    struct DoubleOp : IUnaryOp {
        static float apply(float x) { return x * 2.0f; }
    }
    struct SquareOp : IUnaryOp {
        static float apply(float x) { return x * x; }
    }

    [shader("compute")]
    [numthreads(WG, 1, 1)]
    void apply_generic<T : IUnaryOp, let WG : int>(uint3 tid : SV_DispatchThreadID) {
        if (tid.x < pc.n) {
            y_out[tid.x] = T::apply(x_in[tid.x]);
        }
    }
    """
    x_np = np.linspace(-2.0, 3.0, 256, dtype=np.float32)
    with pahoe.Device(0) as dev:
        k_dbl = pahoe.compile_kernel(generic_src, device=dev, specialize=["DoubleOp", "64"], optimize="high")
        k_sq = pahoe.compile_kernel(generic_src, device=dev, specialize=["SquareOp", "128"], optimize="high")
        assert k_dbl is not k_sq
        assert k_dbl is pahoe.compile_kernel(generic_src, device=dev, specialize=["DoubleOp", "64"], optimize="high")
        assert k_dbl.reflection is not None and k_dbl.reflection.threadgroup == (64, 1, 1)
        assert k_sq.reflection is not None and k_sq.reflection.threadgroup == (128, 1, 1)

        bx = pahoe.asarray(x_np, device=dev)
        out_dbl = pahoe.zeros((256,), device=dev)
        out_sq = pahoe.zeros((256,), device=dev)
        k_dbl(x_in=bx, y_out=out_dbl)
        k_sq(x_in=bx, y_out=out_sq)
        np.testing.assert_allclose(out_dbl.to_numpy(), x_np * 2.0, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(out_sq.to_numpy(), x_np * x_np, rtol=1e-5, atol=1e-5)

        bad = pahoe.compile_source_inprocess(
            generic_src, entry="apply_generic", module_name="bad_spec_mod", specialize=["NoSuchType", "64"]
        )
        assert bad.ok is False
        assert len(bad.diagnostics) > 0


def test_used_parameter_metadata_and_unused_buffer_dispatch():
    src = """
    [[vk::binding(0, 0)]] StructuredBuffer<float> active_buf;
    [[vk::binding(1, 0)]] StructuredBuffer<float> unused_buf;
    [[vk::binding(2, 0)]] RWStructuredBuffer<float> out_buf;
    struct Params { uint n; float gain; };
    [[vk::push_constant]] ConstantBuffer<Params> pc;

    [shader("compute")]
    [numthreads(64, 1, 1)]
    void used_meta_main(uint3 tid : SV_DispatchThreadID) {
        if (tid.x < pc.n) {
            out_buf[tid.x] = active_buf[tid.x] * pc.gain;
        }
    }
    """
    rng = np.random.default_rng(42)
    x_np = rng.normal(size=128).astype(np.float32)
    with pahoe.Device(0) as dev:
        kern = pahoe.compile_kernel(src, device=dev, optimize="default")
        refl = kern.reflection
        assert refl is not None
        by_name = {b.name: b for b in refl.buffers}
        assert by_name["active_buf"].used is True
        assert by_name["unused_buf"].used is False
        assert by_name["out_buf"].used is True
        assert refl.push_used is True
        assert "(unused)" in kern.describe()

        out = pahoe.zeros((128,), device=dev)
        # Omitting unused_buf must succeed via dummy buffer binding
        kern(active_buf=pahoe.asarray(x_np, device=dev), out_buf=out, gain=3.0)
        np.testing.assert_allclose(out.to_numpy(), x_np * 3.0, rtol=1e-5, atol=1e-5)

        # Omitting a used buffer must still raise KeyError loudly
        with pytest.raises(KeyError, match="active_buf"):
            kern(out_buf=out, gain=3.0)


def test_user_attribute_reflection_and_slider_hints():
    src = """
    [__AttributeUsage(_AttributeTargets.Var)]
    struct SliderAttribute {
        float lo;
        float hi;
        float def;
    };

    [__AttributeUsage(_AttributeTargets.Function)]
    struct KernelTagAttribute {
        string label;
        int version;
    };

    [[vk::binding(0, 0)]] RWStructuredBuffer<float> out_buf;
    struct Params {
        uint n;
        [Slider(0.25, 4.0, 1.5)]
        float gain;
    };
    [[vk::push_constant]] ConstantBuffer<Params> pc;

    [KernelTag("demo", 2)]
    [shader("compute")]
    [numthreads(64, 1, 1)]
    void attr_main(uint3 tid : SV_DispatchThreadID) {
        if (tid.x < pc.n) out_buf[tid.x] = pc.gain;
    }
    """
    res = pahoe.compile_source_inprocess(src, entry="attr_main", module_name="attr_mod")
    assert res.ok, res.diagnostics
    refl = res.reflection
    assert refl is not None
    tag = refl.find_attribute("KernelTag")
    assert tag is not None
    assert tag.args == ("demo", 2)

    gain_fld = next(f for f in refl.push_fields if f.name == "gain")
    slider = gain_fld.find_attribute("Slider")
    assert slider is not None
    assert slider.args == pytest.approx((0.25, 4.0, 1.5))

    # Zero // @slider comments needed when reflection carries [Slider(...)]
    hints = pahoe.parse_slider_hints(src, reflection=refl)
    assert hints["gain"] == pytest.approx((0.25, 4.0, 1.5))


def test_cached_specialized_kernel_from_file(tmp_path):
    shader = tmp_path / "generic_file.slang"
    shader.write_text(
        """
        [[vk::binding(0, 0)]] StructuredBuffer<float> inp;
        [[vk::binding(1, 0)]] RWStructuredBuffer<float> outp;
        struct Params { uint n; };
        [[vk::push_constant]] ConstantBuffer<Params> pc;

        interface IOp { static float fn(float v); }
        struct TripleOp : IOp { static float fn(float v) { return v * 3.0f; } }

        [shader("compute")]
        [numthreads(64, 1, 1)]
        void run_file<T : IOp>(uint3 tid : SV_DispatchThreadID) {
            if (tid.x < pc.n) outp[tid.x] = T::fn(inp[tid.x]);
        }
        """,
        encoding="utf-8",
    )
    x_np = np.arange(64, dtype=np.float32)
    with pahoe.Device(0) as dev:
        k1 = dev.cached_specialized_kernel(shader, entry="run_file", specialize=["TripleOp"], optimize="high")
        k2 = dev.cached_specialized_kernel(shader, entry="run_file", specialize=["TripleOp"], optimize="high")
        assert k1 is k2
        out = pahoe.zeros((64,), device=dev)
        k1(inp=pahoe.asarray(x_np, device=dev), outp=out)
        np.testing.assert_allclose(out.to_numpy(), x_np * 3.0, rtol=1e-5, atol=1e-5)


def test_slangc_fallback_inline_reflection_and_cache(tmp_path, monkeypatch):
    try:
        from pahoe.cache import find_slangc

        find_slangc()
    except FileNotFoundError:
        pytest.skip("slangc not available")
    monkeypatch.setenv("PAHOE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("pahoe.runtime.is_inprocess_slang_available", lambda: False)

    rng = np.random.default_rng(21)
    x_np = rng.normal(size=128).astype(np.float32)

    with pahoe.Device(0) as dev:
        kern = pahoe.compile_kernel(_SCALE_BIAS_SLANG, entry="scale_bias", device=dev)
        assert kern.reflection is not None
        assert kern.runtime_compile_info is not None and kern.runtime_compile_info.cache_hit is False
        assert [(b.name, b.binding, b.writable) for b in kern.reflection.buffers] == [
            ("x_buf", 0, False),
            ("out_buf", 1, True),
        ]
        assert [(f.name, f.dtype, f.offset) for f in kern.reflection.push_fields] == [
            ("n", "uint32", 0),
            ("scale", "float32", 4),
            ("bias", "float32", 8),
        ]
        x = pahoe.asarray(x_np, device=dev)
        out = pahoe.zeros((128,), dtype=np.float32, device=dev)
        kern(x_buf=x, out_buf=out, scale=2.5, bias=-1.25)
        np.testing.assert_allclose(out.to_numpy(), x_np * 2.5 - 1.25, rtol=1e-5, atol=1e-5)

        # File kernels take the same reflected fallback path.
        mod_kern = dev.load_slang("ops/axpby_act.slang", entry="axpby_silu", num_buffers=3, push_bytes=12)
        assert mod_kern.reflection is not None
        assert "axpby_silu" in mod_kern.describe()

    with pahoe.Device(0) as dev2:
        kern2 = pahoe.compile_kernel(_SCALE_BIAS_SLANG, entry="scale_bias", device=dev2)
        assert kern2.runtime_compile_info is not None
        assert kern2.runtime_compile_info.cache_hit is True
        assert kern2.reflection == kern.reflection

        with pytest.raises(RuntimeError, match="requires the in-process"):
            pahoe.compile_kernel(_SCALE_BIAS_SLANG, entry="scale_bias", device=dev2, optimize="high")
        with pytest.raises(RuntimeError, match="requires the in-process"):
            pahoe.compile_kernel(_SCALE_BIAS_SLANG, entry="scale_bias", device=dev2, specialize=["X"])
