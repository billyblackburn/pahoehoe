# marimo plugin guide — reactive Slang compile, reflection & sliders

Requires optional marimo (`pip install marimo`; already included in the pixi environment).
Open a new notebook with `pixi run marimo edit my_kernel.py` or
`marimo edit my_kernel.py`, then paste the cells below in order.

**Stepping in for:** manual notebook plumbing around `pahoe.compile_kernel(...)` — compiling a
Slang editor cell, printing reflection metadata, generating sliders from push-constant hints,
and re-dispatching kernels when controls change. `marimo` owns the reactive dependency graph
and widgets; `pahoe` supplies in-process Slang compilation/reflection (`dev.load_slang_source`,
`Kernel.reflection`, `pahoe.editor.parse_slider_hints`). The same pieces power the full
60 FPS [`apps/slang_studio.py`](../../apps/slang_studio.py) app (`pixi run app-slang`).

## Cell 1 — setup and device

```python
import marimo as mo
import numpy as np
import pahoe
from pahoe.editor import parse_slider_hints

dev = pahoe.default_device()
mo.md(f"**Vulkan device:** `{dev.info().name}` (`Vulkan {dev.info().api_version}`)")
```

## Cell 2 — editable Slang source

`// @slider(min, max, default)` comments on float/half push fields are picked up by
`parse_slider_hints`. The `n` push field is auto-filled by `Kernel.__call__` from the writable
output buffer's element count, so only `gain` and `bias` need UI controls.

```python
SHADER = r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out;

struct Params
{
    uint n;
    float gain;   // @slider(0.25, 4.0, 1.5)
    float bias;   // @slider(-1.0, 1.0, 0.25)
};
[[vk::push_constant]] ConstantBuffer<Params> pc;

[shader("compute")] [numthreads(64, 1, 1)]
void scale_bias(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x < pc.n) out[tid.x] = pc.gain * x[tid.x] + pc.bias;
}
"""

source_editor = mo.ui.code_editor(
    value=SHADER,
    language="cpp",
    min_height=260,
    debounce=True,  # avoid recompiling on every keystroke
    label="Slang compute shader",
)
source_editor
```

## Cell 3 — reactive compile and reflection

Editing the code cell invalidates `source_editor.value`, so marimo automatically recompiles and
re-runs every downstream cell that uses `kernel`. Compile errors appear in this cell and
downstream cells wait until the shader is valid again.

```python
kernel = dev.load_slang_source(
    source_editor.value,
    entry="scale_bias",
    module_name="marimo_scale_bias",
)
refl = kernel.reflection
assert refl is not None
mo.md(f"**Reflected signature:** `{kernel.describe()}`")
```

The reflected signature looks like:

```text
scale_bias(x: ro[0], out: rw[1], n: uint32=auto, gain: float32, bias: float32) [numthreads(64, 1, 1)]
```

`Kernel.describe()` is generated from `kernel.reflection`: buffer names/bindings and
read-only/writable modes, push-constant fields (with `=auto` for shaped fields filled from the
output buffer), and the reflected threadgroup size.

## Cell 4 — auto-generated sliders

```python
# Merges `// @slider(min, max, default)` comments with reflected Slang [Slider(...)]
# metadata attributes on push-constant fields.
hints = parse_slider_hints(source_editor.value, reflection=refl)
sliders = mo.ui.dictionary(
    {
        name: mo.ui.slider(
            start=lo,
            stop=hi,
            value=default,
            step=max((hi - lo) / 100.0, 1e-4),
            label=name,
            show_value=True,
        )
        for name, (lo, hi, default) in hints.items()
    }
)
sliders
```

## Cell 5 — reactive dispatch and result

Sliders rerun only this dispatch cell; the compile cell in step 3 does **not** rerun because its
inputs (`source_editor.value`) did not change and `sliders` values are not referenced there.

```python
x_input = pahoe.asarray(np.linspace(-1.0, 1.0, 8, dtype=np.float32), device=dev)
out = pahoe.zeros(x_input.shape, dtype=pahoe.float32, device=dev)

# Buffer names (`x`, `out`) and push fields (`gain`, `bias`) come from Slang reflection.
# With no explicit grid, Kernel.__call__ infers ceil(8 / 64) workgroups from `out` and the
# reflected numthreads, and auto-fills `n = out.size`.
kernel(x=x_input, out=out, **{k: float(v) for k, v in sliders.value.items()})

rows = [
    {"x": float(xv), "out": float(yv)}
    for xv, yv in zip(x_input.to_numpy(), out.to_numpy())
]
mo.ui.table(rows)
```

Move a slider and the table updates from a new Vulkan dispatch (for example, `gain=3.0`,
`bias=-0.5` maps `[-1, …, 1]` to `[-3.5, …, 2.5]`). Edit the shader body or add another
`float` push field with a `// @slider(...)` annotation and the compile, reflection, slider, and
dispatch cells all react automatically.

## More marimo examples

- [`apps/slang_studio.py`](../../apps/slang_studio.py) — full 60 FPS live shader editor with
  code editor, presets, auto-sliders, play/pause, and reflected metadata (`pixi run app-slang`).
- [`apps/nbody.py`](../../apps/nbody.py), [`apps/gray_scott.py`](../../apps/gray_scott.py),
  [`apps/maxwell_photonics.py`](../../apps/maxwell_photonics.py) — reactive GPU simulations.
- [`examples/plugins/ipython_magic.md`](ipython_magic.md) — the `%%slang` cell magic for
  Jupyter/IPython notebooks.
