"""Tests for the zero-dependency core CLI: pahoe run, doctor, cache-clear."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pahoe.__main__ import main as cli_main

_SCALE_SHADER = """
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out;
struct P { uint n; float gain; float bias; };
[[vk::push_constant]] ConstantBuffer<P> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void affine(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) out[i] = x[i] * pc.gain + pc.bias;
}
"""


def test_cli_run_describe_and_dispatch_npy_roundtrip(tmp_path, capsys):
    """pahoe run compiles, reflects (--describe), and dispatches a .slang shader with .npy I/O."""
    shader_p = tmp_path / "affine.slang"
    shader_p.write_text(_SCALE_SHADER, encoding="utf-8")

    # 1. --describe --json (no execution needed)
    rc = cli_main(["run", str(shader_p), "--describe", "--json"])
    assert rc == 0
    desc = json.loads(capsys.readouterr().out)
    assert desc["entry"] == "affine"
    assert [b["name"] for b in desc["buffers"]] == ["x", "out"]
    assert [f["name"] for f in desc["push_fields"]] == ["n", "gain", "bias"]
    assert desc["spv_bytes"] > 0

    # 2. Full dispatch with --input, --param, --output
    in_p = tmp_path / "x.npy"
    out_p = tmp_path / "out.npy"
    x_np = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    np.save(in_p, x_np)

    rc = cli_main(
        [
            "run",
            str(shader_p),
            "--input",
            f"x={in_p}",
            "--output",
            f"out={out_p}",
            "--param",
            "gain=3.0",
            "--param",
            "bias=-1.0",
            "--json",
        ]
    )
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert res["outputs"]["out"]["shape"] == [5]
    saved = np.load(out_p)
    np.testing.assert_allclose(saved, x_np * 3.0 - 1.0, atol=1e-5)

    # 3. Unknown --param fails loudly
    with pytest.raises(ValueError, match="Unknown --param"):
        cli_main(["run", str(shader_p), "--param", "typo=1.0"])
