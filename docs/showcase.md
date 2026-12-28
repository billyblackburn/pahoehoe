# pahoehoe showcase — 30-second demo & two tiny examples

[Back to README](../README.md) · [Standards & architecture](standards/README.md)

<p align="center">
  <a href="assets/promo.mp4"><img src="https://raw.githubusercontent.com/billyblackburn/pahoehoe/main/docs/assets/promo_poster.png?v=5" alt="pahoehoe — 30 second GPU demo" width="720" /></a>
</p>

▶ **[Watch the 30-second demo (MP4)](assets/promo.mp4)** — 1280×720, 30 fps, silent.
The right side is a real pahoehoe Vulkan/Slang run (4,096-star N-body + GPU splat/tonemap);
the left side shows the two shortest ways to use the library. Across the 30 seconds the
camera tilt/zoom/exposure and N-body gravity, softening, and simulation speed all evolve,
with two contrasting galaxy collisions and a slow-motion wide outro.

For runnable plain-Python demos — one per conformance surface plus GPU-kernel/autodiff
showcases, with no notebook runtime — see [`apps/README.md`](../apps/README.md).

> The main README keeps a compact standards-first hero; this page hosts the full demo and
> promo assets. `promo_loop.gif` remains available as a lightweight silent loop for PyPI or
> release posts, and `promo_poster.png` is the poster/link-preview image. To use YouTube or a
> GitHub Release asset instead, replace the video link here while keeping the poster checked in.

---

## 01 — NumPy stays; calls dispatch to Vulkan

```python
import numpy as np
import pahoe

x_np = np.random.default_rng(0).normal(size=(1024, 1024)).astype(np.float32)
x = pahoe.asarray(x_np)          # upload once

e = np.exp(x)                    # NEP-13 ufunc
s = np.cumsum(x, axis=1)         # NEP-18 array function
X = np.fft.rfft2(x)              # complex64 GPU FFT

print(float(e.sum().to_numpy()))
```

That is the whole integration: keep NumPy call sites, move data to the GPU once with
`pahoe.asarray`, and call `.to_numpy()` only at a real result boundary. See
[`examples/quickstart.py`](../examples/quickstart.py) for the runnable version.

## 02 — Or write one tiny Slang kernel

```python
import numpy as np
import pahoe

dev = pahoe.Device(0)

kernel = pahoe.compile_kernel("""
[[vk::binding(0, 0)]] StructuredBuffer<float> a;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> b;
[shader("compute")] [numthreads(64, 1, 1)]
void scale(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < 1024) b[tid.x] = a[tid.x] * 3.0;
}
""", device=dev)

x = pahoe.asarray(np.arange(1024, dtype=np.float32), device=dev)
out = pahoe.zeros((1024,), dtype=pahoe.float32, device=dev)
kernel(a=x, b=out)               # grid inferred from `out`; reflected dispatch
print(out.to_numpy()[:4])        # [0. 3. 6. 9.]
```

Slang is compiled in-process to SPIR-V with no external shader compiler required. The
reflection layer infers the dispatch grid from the writable buffer and accepts arguments by
kernel binding name (`a=`, `b=`).

---

<details>
<summary>Regenerating the promo assets</summary>

The checked-in assets were generated on a Steam Deck (RADV VANGOGH):

```bash
python scripts/make_promo.py          # needs Pillow + ffmpeg + a Vulkan device
```

Outputs:

| File | Purpose |
|---|---|
| [`docs/assets/promo.mp4`](assets/promo.mp4) | 30 s, 1280×720, 30 fps silent H.264 (~10.5 MB) |
| [`docs/assets/promo_poster.png`](assets/promo_poster.png) | 1280×720 poster / YouTube or Release thumbnail |
| [`docs/assets/promo_loop.gif`](assets/promo_loop.gif) | 4.5 s, 640 px, 12 fps silent autoplay loop (~1.9 MB) |

`scripts/make_promo.py` is deterministic: it renders a live N-body + GPU splat/tonemap pass
through pahoehoe and composites the code panels with Pillow before piping raw frames to
`ffmpeg`. An optional GPU bloom pass (2x downsample, separable Gaussian blur, bilinear
upsample/composite; buffers allocated once) adds glow to bright cores with negligible
overhead. The N-body holds its starting pose during the intro, then launches the twin-galaxy
collision as scene 01 begins; scene 02 rewinds the simulation for a fresh collision under a
new camera angle. Camera tilt, zoom, exposure, yaw rate, substep speed, gravity, and softening evolve
across the 30 seconds (wide/push-in for scene 01, overhead-to-side sweep for the closer
scene 02, slow pull-back for the outro). Use `--substeps`, `--dt`, `--gravity`, `--eps`,
and `--gif-start` to tune the pacing; `--no-bloom`, `--bloom-strength`, and
`--bloom-threshold` control the bloom pass.

</details>
