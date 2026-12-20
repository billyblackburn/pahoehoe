# IPython / Jupyter plugin

Requires optional IPython in the notebook environment (`pip install ipython`).

In a Jupyter or IPython notebook:

```python
%load_ext pahoe.magic
import pahoe

dev = pahoe.default_device()
```

Compile a Slang cell directly into a `Kernel` stored in the notebook namespace
(`my_kernel`), with its reflected bindings and push fields printed automatically:

```python
%%slang my_kernel --entry scale_bias --device dev
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out;
struct P { uint n; float s; };
[[vk::push_constant]] ConstantBuffer<P> pc;

[shader("compute")] [numthreads(256, 1, 1)]
void scale_bias(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.n) out[tid.x] = x[tid.x] * pc.s;
}
```

Then use the usual kernel keyword dispatch:

```python
x = pahoe.asarray([1.0, 2.0, 3.0, 4.0], device=dev)
out = pahoe.zeros(x.shape, device=dev)
my_kernel(x=x, out=out, s=3.0)
print(out.to_numpy())
```
