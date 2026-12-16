"""Tests for in-process Slang runtime compilation, reflection, %%slang magic, and live renderer."""

from __future__ import annotations

import numpy as np
import pytest

import pahoe
from pahoe.magic import slang_cell_magic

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


def test_live_editor_render_shader_rgba():
    with pahoe.Device(0) as dev:
        rgba, info = pahoe.render_shader_rgba(
            dev,
            pahoe.DEFAULT_LIVE_SHADER,
            width=256,
            height=192,
            uniforms={"time": 0.5, "freq": 4.0, "swirl": 2.2, "contrast": 1.6},
        )
    assert rgba.shape == (192, 256, 4)
    assert rgba.dtype == np.uint8
    assert rgba[..., 3].min() == 255
    assert int(rgba[..., :3].max()) > 180
    assert info["threadgroup"] == (16, 16, 1)
    assert "time" in [f[0] for f in info["push_fields"]]
