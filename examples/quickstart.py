"""Minimal runnable quickstart for pahoehoe (tested in CI).

Run:
    python examples/quickstart.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def main() -> None:
    dev = pahoe.default_device()
    info = dev.info()
    print(f"Device: {info.name} (Vulkan {info.api_version}, subgroup={info.subgroup_size}, {info.memory_mode})")

    saxpy = pahoe.compile_kernel("""
    [[vk::binding(0, 0)]] StructuredBuffer<float> x;
    [[vk::binding(1, 0)]] StructuredBuffer<float> y;
    [[vk::binding(2, 0)]] RWStructuredBuffer<float> out;
    struct P { uint n; float a; };
    [[vk::push_constant]] ConstantBuffer<P> pc;

    [shader("compute")] [numthreads(256, 1, 1)]
    void saxpy(uint3 tid : SV_DispatchThreadID) {
        if (tid.x < pc.n) out[tid.x] = pc.a * x[tid.x] + y[tid.x];
    }
    """)
    print("Kernel:", saxpy.describe())

    rng = np.random.default_rng(0)
    x_np = rng.normal(size=4096).astype(np.float32)
    y_np = rng.normal(size=4096).astype(np.float32)

    x = pahoe.asarray(x_np)
    y = pahoe.asarray(y_np)
    out = pahoe.zeros(x.shape)

    saxpy(x=x, y=y, out=out, a=2.5)
    pahoe.testing.assert_allclose(out, 2.5 * x_np + y_np)

    probs = pahoe.nn.softmax(out.reshape(64, 64))
    pahoe.testing.assert_allclose(probs.sum(axis=-1), np.ones(64, np.float32), atol=1e-4)
    print("quickstart.py OK (saxpy + softmax verified on Vulkan)")


if __name__ == "__main__":
    main()
