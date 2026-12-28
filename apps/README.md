# pahoehoe interactive apps

[Back to README](../README.md) · [Examples](../examples/README.md) · [Showcase](../docs/showcase.md) ·
[Shaders](../shaders/README.md)

Reactive [marimo](https://marimo.io/) notebooks built directly on the core Slang/Vulkan ABI and
custom kernels. They are reference demos, not part of the core runtime dependency surface.

## Apps

| App | What it demonstrates |
| --- | --- |
| [`gray_scott.py`](gray_scott.py) | 60 FPS GPU Gray-Scott reaction-diffusion (`domains/gray_scott.slang`) with live MJPEG stream and HUD |
| [`nbody.py`](nbody.py) | 60 FPS GPU N-body galaxy simulation and bloom/splat rendering (`domains/nbody.slang` + inline Slang render passes) |
| [`power_plants_map.py`](power_plants_map.py) | 60 FPS GPU-rendered global power-plant map (Polars pivot + inline Slang rasterizer; downloads/caches the WRI CSV on first run) |
| [`bayesian_hmc.py`](bayesian_hmc.py) | Interactive PyMC-style Bayesian HMC using Slang `[Differentiable]`/`bwd_diff()` parallel chains (`pahoe.mcmc`) |
| [`slang_studio.py`](slang_studio.py) | Live Slang shader studio: edit code, hot-compile through `libslang-compiler.so`, reflected slider controls, 60 FPS Vulkan render stream |

[`_stream.py`](_stream.py) is the shared helper for the daemon localhost MJPEG streamer, FPS EMA,
frame pacing, HUD overlays, and JPEG encoding.

## Run

With the pixi environment installed:

```bash
pixi run app-gray-scott   # marimo run apps/gray_scott.py
pixi run app-nbody        # marimo run apps/nbody.py
pixi run app-power-map    # marimo run apps/power_plants_map.py
pixi run app-slang        # marimo run apps/slang_studio.py
pixi run app-hmc          # marimo edit apps/bayesian_hmc.py (interactive editing session)

# or directly:
pixi run marimo run apps/nbody.py
```

Open the printed localhost URL in a browser for the live stream. The live-view apps need a Vulkan
device (RADV/NVIDIA, or a fast Lavapipe setup) and encode JPEG frames with Pillow; `power_plants_map`
also needs Polars and network access on first load. `slang_studio` additionally exercises the
in-process Slang compiler for hot reload (if `libpahoe_slang.so` is unavailable it can fall back to
the `slangc` compile path with the documented feature limits).

For non-notebook examples and integration recipes, start at [`examples/README.md`](../examples/README.md)
and [`examples/integrations/README.md`](../examples/integrations/README.md).
