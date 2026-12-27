"""Tests for kernel authoring ergonomics, use_device() scoping, and pretty terminal output."""

from __future__ import annotations

import json
import re
import struct
import subprocess
import sys

import numpy as np
import pahoe
import pytest
from pahoe import __main__ as cli
from pahoe._pretty import fmt_bytes, render_box, use_color

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def test_lazy_imports_stay_zero_optional_deps():
    code = (
        "import sys, pahoe; "
        "banned = ('scipy', 'polars', 'duckdb', 'pandas', 'pyarrow', 'PIL', 'marimo', 'arviz', 'sklearn', 'torch'); "
        "loaded = [m for m in banned if m in sys.modules]; "
        "assert not loaded, f'Unexpected eager imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.vulkan
def test_slang_kernel_saxpy_and_source_inspection():
    rng = np.random.default_rng(0)
    x_np = rng.normal(size=257).astype(np.float32)
    y_np = rng.normal(size=257).astype(np.float32)
    a = 2.5

    with pahoe.use_device(0) as dev:
        kern = pahoe.slang_kernel(
            "out[i] = pc.a * x[i] + y[i];",
            buffers={"x": "float", "y": "ro float", "out": "rw float"},
            params={"a": "float"},
            entry="saxpy",
            threads=64,
        )
        assert kern.slang_source is not None
        assert "[[vk::binding(0, 0)]] StructuredBuffer<float> x;" in kern.slang_source
        assert "[[vk::binding(1, 0)]] StructuredBuffer<float> y;" in kern.slang_source
        assert "[[vk::binding(2, 0)]] RWStructuredBuffer<float> out;" in kern.slang_source
        assert "if (i >= pc.n) return;" in kern.slang_source
        assert "void saxpy(" in kern.slang_source

        desc = kern.describe()
        assert "saxpy(" in desc
        assert "out: rw[2]" in desc
        assert "n: uint32=auto" in desc
        assert "numthreads(64, 1, 1)" in desc

        summary = kern.summary(color=False)
        assert "╭─ Kernel · saxpy" in summary
        assert "Execution" in summary
        assert "Buffers" in summary
        assert "Push constants" in summary
        assert "[2] rw" in summary
        assert "uint32 (auto)" in summary
        assert not _ANSI_RE.search(summary)

        x = pahoe.asarray(x_np)
        y = pahoe.asarray(y_np)
        out = pahoe.zeros(x_np.shape, dtype=np.float32)

        dev.reset_stats()
        kern(x=x, y=y, out=out, a=a)
        st = dev.stats()
        assert st.dispatches == 1
        assert st.uploads == 0
        assert st.downloads == 0

        np.testing.assert_allclose(out.to_numpy(), a * x_np + y_np, rtol=1e-5, atol=1e-5)


@pytest.mark.vulkan
def test_slang_kernel_helpers_and_autodiff():
    x_np = np.array([-2.0, -0.5, 0.0, 1.0, 3.0], dtype=np.float32)
    with pahoe.use_device(0):
        kern = pahoe.slang_kernel(
            """
            float v = x[i];
            y[i] = f(v);
            var dv = diffPair(v);
            bwd_diff(f)(dv, 1.0f);
            dx[i] = dv.d;
            """,
            buffers={"x": "float", "y": "rw float", "dx": "rw float"},
            helpers="""
            [Differentiable]
            float f(float t) { return t * t + 3.0f * t; }
            """,
            entry="quad_bwd",
        )
        x = pahoe.asarray(x_np)
        y = pahoe.zeros(x_np.shape, dtype=np.float32)
        dx = pahoe.zeros(x_np.shape, dtype=np.float32)
        kern(x=x, y=y, dx=dx)

        np.testing.assert_allclose(y.to_numpy(), x_np * x_np + 3.0 * x_np, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(dx.to_numpy(), 2.0 * x_np + 3.0, rtol=1e-5, atol=1e-5)


def test_slang_kernel_auto_guard_false_and_validation():
    src = pahoe.build_slang_source(
        "if (tid.x < 16u) out[tid.x] = float(tid.x);",
        buffers={"out": ("rw", np.float32)},
        auto_guard=False,
        threads=16,
    )
    assert "struct Params" not in src
    assert "if (i >= pc.n)" not in src
    assert "[numthreads(16, 1, 1)]" in src

    with pytest.raises(ValueError, match="at least 1"):
        pahoe.build_slang_source("out[i] = 0;", buffers={})
    with pytest.raises(ValueError, match="Invalid buffer identifier"):
        pahoe.build_slang_source("out[i] = 0;", buffers={"bad-name": "rw float"})
    with pytest.raises(ValueError, match="Invalid buffer mode"):
        pahoe.build_slang_source("out[i] = 0;", buffers={"out": "wo float"})
    with pytest.raises(ValueError, match="Unsupported Slang type"):
        pahoe.build_slang_source("out[i] = 0;", buffers={"out": "rw complex999"})
    with pytest.raises(ValueError, match="collides"):
        pahoe.elementwise("x[i]", inputs=("x",), out="x")
    with pytest.raises(ValueError, match="empty"):
        pahoe.elementwise("   ", inputs=("x",))
    with pytest.raises(ValueError, match="collides"):
        pahoe.elementwise("x", inputs=("x",), params={"x": "float"})
    with pytest.raises(ValueError, match="collides"):
        pahoe.elementwise("x", inputs=("x",), out="out", params={"out": "float"})


@pytest.mark.vulkan
def test_elementwise_fused_expression():
    rng = np.random.default_rng(7)
    x_np = rng.normal(size=1025).astype(np.float32)
    y_np = rng.normal(size=1025).astype(np.float32)

    with pahoe.use_device(0):
        k = pahoe.elementwise(
            "a * x + sin(y)",
            inputs=("x", "y"),
            params={"a": "float"},
            entry="saxpy_sin",
        )
        assert k.slang_source is not None
        assert "float _expr(float x, float y, float a)" in k.slang_source
        assert "out[i] = _expr(x[i], y[i], pc.a);" in k.slang_source

        x = pahoe.asarray(x_np)
        y = pahoe.asarray(y_np)
        out = pahoe.zeros(x_np.shape, dtype=np.float32)
        k(x=x, y=y, out=out, a=1.75)

        expected = np.float32(1.75) * x_np + np.sin(y_np)
        np.testing.assert_allclose(out.to_numpy(), expected, rtol=1e-5, atol=1e-5)


def test_build_slang_source_byte_buffers_and_entry_args():
    src = pahoe.build_slang_source(
        "out.Store(i * 4u, x.Load(i * 4u));",
        buffers={"x": "byte", "out": ("rw", "byte")},
        params={"n": "uint"},
        entry="copy_bytes",
        entry_args="uint3 tid : SV_GroupThreadID",
    )
    assert "[[vk::binding(0, 0)]] ByteAddressBuffer x;" in src
    assert "[[vk::binding(1, 0)]] RWByteAddressBuffer out;" in src
    assert "void copy_bytes(uint3 tid : SV_GroupThreadID)" in src
    assert "if (i >= pc.n) return;" in src

    with pytest.raises(ValueError, match="auto_guard"):
        pahoe.build_slang_source(
            "out[i] = 1.0f;",
            buffers={"out": "rw float"},
            auto_guard=True,
            entry_args="uint3 gid : SV_GroupID",
        )
    with pytest.raises(ValueError, match="entry_args cannot be empty"):
        pahoe.build_slang_source("out[i] = 1.0f;", buffers={"out": "rw float"}, entry_args="  ")


@pytest.mark.vulkan
def test_slang_kernel_raw_source_and_builtin_module():
    raw_src = r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out_buf;
struct Params { uint n; float add; };
[[vk::push_constant]] ConstantBuffer<Params> pc;
groupshared float tile[64];

[shader("compute")] [numthreads(64, 1, 1)]
void raw_group_kernel(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint i = gid.x * 64u + tid.x;
    tile[tid.x] = x[i];
    GroupMemoryBarrierWithGroupSync();
    if (i < pc.n) out_buf[i] = tile[tid.x] + pc.add;
}
"""
    rng = np.random.default_rng(11)
    x_np = rng.normal(size=128).astype(np.float32)
    a_np = rng.normal(size=64).astype(np.float32)
    b_np = rng.normal(size=64).astype(np.float32)

    with pahoe.use_device(0):
        kern = pahoe.slang_kernel(raw_src, entry="raw_group_kernel")
        assert kern is pahoe.slang_kernel(source=raw_src, entry="raw_group_kernel")
        assert kern.slang_source == raw_src
        assert "raw_group_kernel(" in kern.describe()
        assert "groupshared" in kern.slang_source
        x = pahoe.asarray(x_np)
        out = pahoe.zeros((128,), dtype=np.float32)
        kern(x=x, out_buf=out, add=1.5)
        np.testing.assert_allclose(out.to_numpy(), x_np + 1.5, rtol=1e-5, atol=1e-5)

        # Built-in module source is inspectable and loads through the same API.
        mod_src = pahoe.shader_source("ops/axpby_act.slang")
        assert "axpby_silu" in mod_src
        assert "ops/axpby_act.slang" in pahoe.shader_names()
        mod_kern = pahoe.slang_kernel(module="ops/axpby_act.slang", entry="axpby_silu")
        assert mod_kern.slang_source == mod_src
        assert mod_kern.reflection is not None
        a = pahoe.asarray(a_np)
        b = pahoe.asarray(b_np)
        fused = pahoe.zeros((64,), dtype=np.float32)
        mod_kern(a_buf=a, b_buf=b, out_buf=fused, alpha=1.25, beta=-0.5)
        z = np.float32(1.25) * a_np + np.float32(-0.5) * b_np
        expected = z / (1.0 + np.exp(-z))
        np.testing.assert_allclose(fused.to_numpy(), expected, rtol=1e-5, atol=1e-5)

    with pytest.raises(ValueError, match="raw-Slang mode"):
        pahoe.slang_kernel(source=raw_src, body="out[i] = 0;")
    with pytest.raises(ValueError, match="raw-Slang mode"):
        pahoe.slang_kernel(raw_src, params={"a": "float"})
    with pytest.raises(ValueError, match="at least 1"):
        pahoe.slang_kernel("out[i] = 0;", buffers={})
    with pytest.raises(ValueError, match="not both"):
        pahoe.slang_kernel(source=raw_src, module="ops/axpby_act.slang")
    with pytest.raises(ValueError, match="requires body"):
        pahoe.slang_kernel()


@pytest.mark.vulkan
def test_slang_kernel_raw_push_bytes():
    src = r"""
[[vk::binding(0, 0)]] RWStructuredBuffer<float> out;
struct Params { uint n; float4 v; float2 a[2]; float scale; };
[[vk::push_constant]] ConstantBuffer<Params> pc;
[shader("compute")] [numthreads(8, 1, 1)]
void raw_push_kernel(uint3 tid : SV_DispatchThreadID) {
    out[tid.x] = pc.scale * (pc.a[0].x + pc.a[1].y);
}
"""
    with pahoe.use_device(0):
        kern = pahoe.slang_kernel(source=src, entry="raw_push_kernel")
        assert kern.reflection is not None
        assert kern.push_bytes == 64
        fields = {f.name: (f.dtype, f.count, f.offset, f.size) for f in kern.reflection.push_fields}
        assert fields["v"] == ("float32", 4, 16, 16)
        assert fields["a"] == ("unknown", 1, 32, 16)
        assert fields["scale"] == ("float32", 1, 48, 4)

        out = pahoe.zeros((8,), dtype=np.float32)
        raw = bytearray(64)
        struct.pack_into("<I", raw, 0, 8)
        struct.pack_into("<2f2f", raw, 32, 1.5, 2.0, 3.0, 2.25)
        struct.pack_into("<f", raw, 48, 2.0)
        kern(out=out, push=bytes(raw), grid=(1, 1, 1))
        np.testing.assert_allclose(out.to_numpy(), np.full((8,), 7.5, np.float32))

        with pytest.raises(ValueError, match="exactly 64 bytes"):
            kern(out=out, push=bytes(raw[:-4]), grid=(1, 1, 1))
        with pytest.raises(TypeError, match="Cannot pass both"):
            kern(out=out, push=bytes(raw), scale=1.0)
        with pytest.raises(TypeError, match="pass raw push="):
            kern(out=out, v=(0.0, 0.0, 0.0, 0.0), a=(1.0, 2.0), scale=1.0)


@pytest.mark.vulkan
def test_use_device_scoping():
    dev = pahoe.Device(0)
    try:
        with pahoe.use_device(dev) as scoped:
            assert scoped is dev
            assert pahoe.default_device() is dev
            arr = pahoe.zeros((8,), dtype=np.float32)
            assert arr.device is dev

            with pytest.raises(RuntimeError, match="boom"):
                with pahoe.use_device(0) as inner:
                    assert inner is not dev
                    assert pahoe.default_device() is inner
                    raise RuntimeError("boom")
            # Inner temporary device must be closed, outer restored and still open.
            assert inner._ptr == 0
            assert pahoe.default_device() is dev
            assert dev._ptr != 0
        # Caller-owned Device passed to use_device(dev) must stay open.
        assert dev._ptr != 0
    finally:
        dev.close()

    with pytest.raises(RuntimeError, match="closed"):
        with pahoe.use_device(dev):
            pass

    with pytest.raises(TypeError, match="use_device"):
        with pahoe.use_device("gpu0"):  # type: ignore[arg-type]
            pass


@pytest.mark.vulkan
def test_pretty_formatting_and_doctor(capsys, monkeypatch):
    assert fmt_bytes(0) == "0 B"
    assert fmt_bytes(512) == "512 B"
    assert fmt_bytes(4096) == "4.0 KiB"
    assert fmt_bytes(5 * 1024 * 1024) == "5.00 MiB"
    assert fmt_bytes(2 * 1024 * 1024 * 1024) == "2.00 GiB"

    monkeypatch.setenv("NO_COLOR", "1")
    assert use_color() is False
    assert use_color(True) is True
    box = render_box("Title", [("Sec", [("k", "v")])])
    assert not _ANSI_RE.search(box)
    box_lines = box.splitlines()
    assert len({len(line) for line in box_lines}) == 1

    with pahoe.use_device(0) as dev:
        info_s = str(dev.info())
        assert dev.name in info_s
        assert "Vulkan " in info_s
        assert "subgroup " in info_s

        initial = dev.stats()
        assert initial == pahoe.DeviceStats()
        assert str(initial) == "dispatches=0 | uploads=0 (0 B) | downloads=0 (0 B) | syncs=0"

        k = pahoe.elementwise("x + 1.0f", inputs=("x",))
        colored = k.summary(color=True)
        plain = k.summary(color=False)
        assert _ANSI_RE.search(colored)
        assert not _ANSI_RE.search(plain)
        assert _ANSI_RE.sub("", colored) == plain

    rc_text = cli._cmd_doctor(0, as_json=False)
    out_text = capsys.readouterr().out
    assert rc_text == 0
    assert "╭─ pahoehoe doctor" in out_text
    assert "Runtime" in out_text
    assert "Device [0]" in out_text
    assert "Smoke Test" in out_text
    assert "✓ OK" in out_text

    rc_json = cli._cmd_doctor(0, as_json=True)
    out_json = capsys.readouterr().out
    assert rc_json == 0
    payload = json.loads(out_json)
    assert payload["pahoehoe"] == pahoe.__version__
    assert payload["smoke_test"]["ok"] is True
    assert payload["smoke_test"]["values"] == [10.0, 11.0, 12.0, 13.0]


@pytest.mark.vulkan
def test_show_and_object_summaries(capsys):
    def _assert_aligned_box(text: str, title_prefix: str) -> None:
        assert not _ANSI_RE.search(text)
        lines = text.splitlines()
        assert lines[0].startswith(f"╭─ {title_prefix}")
        assert lines[-1].startswith("╰")
        assert len({len(line) for line in lines}) == 1, f"Unaligned box:\n{text}"

    with pahoe.use_device(0) as dev:
        arr = pahoe.zeros((16, 4), dtype=np.float32)
        bool_arr = pahoe.zeros((8,), dtype=np.bool_)
        buf = dev.buffer((32,), dtype=np.float32)
        info = dev.info()
        stats = dev.stats()
        k = pahoe.elementwise("x + 1.0f", inputs=("x",))

        dev.reset_stats()
        _assert_aligned_box(arr.summary(color=False), "Array")
        _assert_aligned_box(bool_arr.summary(color=False), "Array")
        assert "backing" in bool_arr.summary(color=False)
        assert dev.stats().downloads == 0  # zero-transfer invariant

        _assert_aligned_box(buf.summary(color=False), "Buffer")
        _assert_aligned_box(info.summary(color=False), "DeviceInfo")
        _assert_aligned_box(stats.summary(color=False), "DeviceStats")
        _assert_aligned_box(dev.summary(color=False), "Device [0]")
        _assert_aligned_box(dev.memory_summary(color=False), "Vulkan Memory Summary")
        _assert_aligned_box(k.summary(color=False), "Kernel")

        with pahoe.advised("demo", device=dev, quiet=True) as rep:
            _ = arr + 1.0
        _assert_aligned_box(rep.box(color=False), "Advised · demo")

        pahoe.show(arr, color=False)
        _assert_aligned_box(capsys.readouterr().out.rstrip("\n"), "Array")
        pahoe.show(rep, color=False)
        _assert_aligned_box(capsys.readouterr().out.rstrip("\n"), "Advised · demo")
        pahoe.show(42, color=False)
        _assert_aligned_box(capsys.readouterr().out.rstrip("\n"), "int")

        if dev.external_memory_caps().get("semaphore_sync_fd_export"):
            with dev.create_external_semaphore(handle_type="sync_fd") as sem:
                _assert_aligned_box(sem.summary(color=False), "ExternalSemaphore")
