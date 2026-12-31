# pahoehoe apps

[Back to README](../README.md) · [Examples](../examples/README.md) · [Showcase](../docs/showcase.md) ·
[Shaders](../shaders/README.md)

Plain-Python reference apps built directly on pahoehoe's public APIs — **no notebook
framework or marimo runtime**. The top level has **one app per conformance surface**
(Array API, NumPy, Arrow C Data, DLPack, plus the new `pahoe.Image` and NetworkX backend
plugin surfaces); [`showcase/`](showcase/) keeps the GPU-kernel / autodiff / Slang studio
demos. Headless defaults render one frame and exit; `--serve` runs a lightweight localhost
HTML + MJPEG viewer from the stdlib `http.server` (`_stream.py`).

## Surface apps (`apps/*_app.py`)

| App | Surface | What it demonstrates | Optional extra |
| --- | --- | --- | --- |
| [`array_api_app.py`](array_api_app.py) | Array API 2025.12 | Animated Julia set computed purely through `pahoe.array_api` (`xp.*`) — escape-time math, smooth 5-stop palette, uint32 RGBA packing; zero uploads and one display download per frame | — |
| [`numpy_app.py`](numpy_app.py) | NumPy NEP-13/18 | Identical `_gs_step()` written in standard NumPy calls (`np.roll` + operators) runs on CPU NumPy for parity and on GPU `pahoe.Array`; Gray-Scott reaction-diffusion with zero custom Slang kernels | — |
| [`arrow_app.py`](arrow_app.py) | Apache Arrow C Data | Nullable PyArrow telemetry table → Arrow C Data import → GPU Kleene filter + GPU grouped mean/count → PyArrow export, checked against a NumPy reference per frame; bar-chart render of the GPU result | `pyarrow` (`pahoehoe[arrow]`) |
| [`dlpack_app.py`](dlpack_app.py) | DLPack | Producer device A → `empty_shareable` → `kDLVulkan` (device type 7) DLPack PyCapsule → consumer device B zero-copy import → GPU tonemap; verifies producer 0 up/0 down, consumer 0 up/1 display down; CPU DLPack + raw FD handoff checks | — |
| [`image_app.py`](image_app.py) | `pahoe.Image` | Uploaded RGBA8 pattern → GPU NV12 (BT.709 limited) → RGBA8 → linear resize → custom Slang `Texture2D` + `SamplerState` → `RWTexture2D` swirl/vignette kernel → RGBA8; zero host transfers in the image graph | — |
| [`networkx_app.py`](networkx_app.py) | NetworkX backend plugin | Barabási–Albert graph analyzed with `backend="pahoe"`: GPU PageRank every frame (checked against the pure-Python reference), BFS shortest-path lengths, shortest path, and connected components; animated glow visualization | `networkx` (`pahoehoe[networkx]`) |

## Showcase apps (`apps/showcase/`)

| App | What it demonstrates |
| --- | --- |
| [`nbody.py`](showcase/nbody.py) | GPU N-body galaxy simulation: tiled O(N²) Slang gravity + sub-pixel Gaussian starfield, quarter-res bloom, ACES tonemapper |
| [`gray_scott.py`](showcase/gray_scott.py) | Pure Slang Gray-Scott reaction-diffusion ping-pong + GPU 5-stop colormap pass |
| [`power_plants_map.py`](showcase/power_plants_map.py) | 34,936-plant WRI Global Power Plant GPU map: Polars pivot + Slang additive glow splats (`showcase/shaders/power_plants_map.slang`), timeline/fuel/CF anomaly rings (downloads/caches the 12 MB CSV on first run) |
| [`bayesian_hmc.py`](showcase/bayesian_hmc.py) | Parallel-chain Hamiltonian Monte Carlo via Slang `[Differentiable]`/`bwd_diff()` (`pahoe_workloads.mcmc`) with inline SVG posterior plots and standalone HTML report |
| [`slang_studio.py`](showcase/slang_studio.py) | Live Slang shader studio: in-process compile + reflection, `// @slider(...)` defaults / `--set` overrides, `--preset` or `--code-file` shaders, 60 FPS Vulkan render stream |

[`_stream.py`](_stream.py) is the shared plain-Python helper: HUD/JPEG encoding (Pillow optional,
imported lazily), pure-stdlib PNG/PPM snapshots, the daemon `ThreadingHTTPServer` MJPEG + HTML viewer,
frame pacing/FPS EMA, and shared `--frames`/`--out`/`--serve` CLI plumbing. Custom Slang kernels for
these apps live in colocated `apps/shaders/` and `apps/showcase/shaders/` files.

## Run

Everything is plain Python (`python apps/<app>.py`); no marimo or notebook runtime is needed.

```bash
# Surface apps — headless one-frame smoke (works with NumPy + Vulkan only)
python apps/array_api_app.py
python apps/numpy_app.py --size 128 --substeps 2
python apps/arrow_app.py --rows 4000
python apps/dlpack_app.py --width 128
python apps/image_app.py --width 160 --height 120
PYTHONPATH=/path/to/networkx python apps/networkx_app.py --nodes 80

# Save a deterministic PNG frame / sequence
python apps/array_api_app.py --frames 3 --out julia.png
python apps/image_app.py --out-dir frames/

# Live localhost viewer (HTML at /, MJPEG at /stream.mjpg)
python apps/numpy_app.py --serve
python apps/arrow_app.py --serve
python apps/showcase/nbody.py --serve

# Pixi tasks (same commands)
pixi run app-array-api     pixi run app-numpy      pixi run app-arrow
pixi run app-dlpack        pixi run app-image      pixi run app-networkx
pixi run app-nbody         pixi run app-gray-scott pixi run app-power-map
pixi run app-slang         pixi run app-hmc
```

### Common CLI flags (`_stream.add_common_args`)

| Flag | Meaning |
| --- | --- |
| `--frames N` | Headless frames to render before exiting (default: 1) |
| `--out PATH` | Save the final frame as `.png`/`.ppm` (stdlib) or `.jpg` (Pillow) |
| `--out-dir DIR` | Save every headless frame as `DIR/frame_NNNN.png` |
| `--fps N` | Target FPS / headless frame step (default: 60) |
| `--serve` | Serve the live localhost HTML + MJPEG viewer |
| `--serve-seconds S` | Auto-stop `--serve` after S seconds (CI smoke runs) |
| `--open` | Open the viewer URL in a browser when using `--serve` |

App-specific flags replace the old notebook widgets (for example `nbody.py --preset spiral_disk
--n-bodies 4096`, `gray_scott.py --preset Coral --feed 0.0545`, `power_plants_map.py --region
Europe --color-mode capacity --year 2000 --fuel Solar --fuel Wind`, `slang_studio.py --set
swirl=4.0` or `--code-file my_shader.slang`). Run any app with `--help` for the full list.

### Output and dependency notes

- **Headless frames** write PNG/PPM with only the standard library + NumPy; no Pillow is needed
  unless you request JPEG/MJPEG. `--serve` streaming needs optional Pillow
  (`pip install 'pahoehoe[apps]'`); if it is missing, the viewer reports a clear error.
- **Arrow app:** the threshold Column is uploaded per frame before the measured GPU stage, and
  pahoe's Arrow `filter`/`groupby` perform small internal host metadata syncs; the summary prints
  `meta_uploads`/`meta_downloads` alongside `dispatches` honestly.
- **NetworkX app:** graph algorithms run on GPU kernels and results return as Python dicts/sets at
  the NetworkX API boundary; the rotating layout is display-only. Install `networkx`
  (`pip install 'pahoehoe[networkx]'`) or the app prints `SKIP`.
- **Power plants map:** requires optional `polars` (lazy import; the app prints `SKIP` if missing)
  and reads `~/.cache/pahoehoe/datasets/global_power_plant_database.csv`
  (downloaded on first run) or `--data PATH`; if the dataset is unavailable the app prints `SKIP`
  instead of failing.
- **Bayesian HMC:** `--out report.html` (or `report.svg`) writes a standalone report; `--open`
  opens a temporary HTML report in a browser.

For the community/official Slang ecosystem (SlangPy, slang-torch, slang-rhi, CoopMat/CoopVec,
`slang.neural`/`neural.slang`, authoring tools) and whether any should replace our Slang
bridge/runtime, see [`docs/slang-ecosystem.md`](../docs/slang-ecosystem.md).

For non-app examples and integration recipes, start at [`examples/README.md`](../examples/README.md)
and [`examples/integrations/README.md`](../examples/integrations/README.md).
