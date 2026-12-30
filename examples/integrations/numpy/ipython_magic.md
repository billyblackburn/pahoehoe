# IPython / Jupyter plugin

Requires optional IPython in the notebook environment (`pip install ipython`).

**Stepping in for:** a manual `pahoe.compile_kernel(SLANG, entry=...)` call plus assigning the
returned `Kernel` to a variable. `%%slang` is an IPython cell magic that compiles the cell's
Slang source in-process, reflects buffer bindings and push-constant fields, creates the Vulkan
pipeline, and stores the resulting kernel in the notebook namespace under the chosen name.

## Load the extension and pick a device

```python
%load_ext pahoe.magic   # registers the %%slang cell magic for this notebook
import pahoe

dev = pahoe.default_device()  # stays in the notebook namespace, referenced by --device below
```

## Write and compile a Slang kernel in one cell

The first argument after `%%slang` is the variable name to create (`my_kernel`). `--entry`
selects the Slang entry point; `--device dev` resolves the existing `dev` variable.

```python
%%slang my_kernel --entry scale_bias --device dev
// Bindings are numbered contiguously from binding 0:
// binding 0 = read-only input buffer x, binding 1 = writable output buffer out.
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out;

// Push constants (<= 128 bytes); field names become keyword arguments on dispatch.
struct P { uint n; float s; };
[[vk::push_constant]] ConstantBuffer<P> pc;

// Thread group shape is reflected; SV_DispatchThreadID.x is the global element index.
[shader("compute")] [numthreads(256, 1, 1)]
void scale_bias(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.n) out[tid.x] = x[tid.x] * pc.s;  // tail guard past n elements
}
```

The magic prints the reflected signature (entry, threadgroup size, buffers, push-constant
size/fields) and binds `my_kernel` to the compiled `Kernel`.

## Run the compiled kernel with normal keyword dispatch

```python
# Allocate Vulkan buffers matching the kernel's float bindings.
x = pahoe.asarray([1.0, 2.0, 3.0, 4.0], device=dev)
out = pahoe.zeros(x.shape, device=dev)

# Keyword names match the reflected bindings (x, out) and push fields (n, s).
# Because grid is omitted, the kernel infers the workgroup count from out's shape and the
# reflected numthreads, and auto-fills push field n with out.size; only s is passed explicitly.
my_kernel(x=x, out=out, s=3.0)
print(out.to_numpy())  # [ 3.  6.  9. 12.]
```
