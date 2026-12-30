# Slang ecosystem watchlist — project-by-project

[Back to README](../README.md) · [Standards & roadmap](standards/README.md) ·
[Integration guide](../examples/integrations/README.md) · [Apps](../apps/README.md)

**Last reviewed:** 2026-12-28 against pahoehoe `f30ab72`, pinned Slang `2026.24.2`.

This is a living chart of the community and official Slang ecosystem projects that
overlap with pahoehoe's Slang-facing surface. It exists so we keep up with the field
without accidentally trading away pahoehoe's constraints: **one required Python
dependency (`numpy`)**, a lean C11 Vulkan runtime (bundled Slang + vendored `vkinterop`),
strict kernel ABI, and tested coverage on **RADV (Steam Deck) + Lavapipe + VVL**.

**Status legend:** `Keep ours` · `Watch` · `Optional recipe/docs` · `Don't adopt in core`

## Decision rules

Before replacing any in-tree piece with a community project, it must pass all of these:

1. **Dependency footprint** — does not add a required Python/native dependency beyond
   `numpy` + the bundled runtime (optional extras must stay lazy and clearly scoped).
2. **Portability** — works on the verified baseline (Linux `x86_64`/`aarch64`, Vulkan 1.2+,
   AMD RADV + Intel Arc/ANV + Mesa Lavapipe + VVL), not only one vendor or Windows.
3. **Interop preserved** — keeps one `pahoe.Array`/buffer model and existing
   DLPack / Arrow C Data / NumPy / `pahoe.Image` external-memory handoff
   (`DMA_BUF`, DRM modifiers, `OPAQUE_FD`, `SYNC_FD`).
4. **ABI / API stability** — no unstable upstream C++ ABI or experimental compiler module
   in our critical path.
5. **Real code reduction** — replaces code we actually maintain, with equal or better
   validation, error messages, and test coverage.

## Project-by-project chart

| Project | What it is (reviewed state) | Overlap with ours | Verdict / action | Signals to revisit |
| --- | --- | --- | --- | --- |
| **[SlangPy](https://github.com/shader-slang/slangpy)** ([docs](https://slangpy.shader-slang.org/)) | Official Python framework over Slang + [`slang-rhi`](https://github.com/shader-slang/slang-rhi): automatic argument marshalling, reflection-driven dispatch, `Tensor` autodiff, optional PyTorch integration (`slangpy-torch`), `spy.ui`/window tooling. PyPI `0.43.1` (Apache-2.0); compiled wheels with a large bundled third-party stack (ImGui, glfw, OpenEXR, LMDB, etc.) and its own Slang compiler. | Closest: our `csrc/pahoe_slang.{h,cpp}` + `python/pahoe/slang_rt.py` compiler/reflection bridge, `pahoe.kernels`, keyword dispatch, `pahoe.editor` / `apps/showcase/slang_studio.py`, and future high-level PyTorch autograd ergonomics. | **Optional recipe/docs — not a core replacement.** It would duplicate our `Device`/`Buffer`/`Array` model, add a heavy required dependency and a second Slang compiler version, and break the 1-Python-dep stance. Recommend it to users who want a full high-level Slang/PyTorch framework; borrow API ideas only. | Revisit if we need automatic struct/tensor marshalling we do not want to own, or if SlangPy gains zero-copy interop with `pahoe.Array`/our DLPack path without pulling the full runtime into core. |
| **[slang-torch](https://github.com/shader-slang/slang-torch)** | PyTorch kernel authoring in Slang with generated bindings and differentiable tensor views. PyPI `1.3.22` (MIT); requires `torch>=2.3.1`; README documents CUDA Toolkit 12+ / CUDA-capable GPU. Slang's own docs route new PyTorch users to SlangPy and mark the old Slang-Torch guide deprecated. | Overlaps with our planned PyTorch `torch.library` / `torch.compile` wrappers around `pahoe.torch_slang_op`. | **Design reference only — do not depend on it.** It cannot serve RADV/Lavapipe or non-CUDA users, and our bridge stays on DLPack + Vulkan. Study its autograd/binding ergonomics for the upcoming wrappers. | Revisit only if we explicitly add a CUDA-only optional recipe for PyTorch users; otherwise treat as legacy/SlangPy-superseded. |
| **[slang-rhi](https://github.com/shader-slang/slang-rhi)** | C++20 render hardware interface (evolved from Slang's gfx layer): Vulkan/D3D11/D3D12/Metal/CUDA/WGPU/CPU, resource heaps, ray tracing, presentation. Apache-2.0 with LLVM exception. README states the public API is under active development and **source/binary compatibility is not guaranteed** between revisions. | Overlaps with `csrc/pahoe_runtime.{c,h}`, vendored `vkinterop`, and our EGL/Wayland/display demos. | **Don't adopt in core.** C++20 + VMA + large backend surface vs our ~130 KB C11 runtime; unstable ABI; would not replace our tested `DMA_BUF`/DRM-modifier NV12 + `OPAQUE_FD`/`SYNC_FD` image handoff or the C SDK. | Revisit only if pahoehoe adds broad graphics/ray-tracing/presentation backends beyond Vulkan, or if a small Vulkan-only build with a stable ABI emerges. |
| **Slang `CoopMat` / `CoopVec` stdlib** ([CoopVec blog](https://shader-slang.org/blog/2025/01/30/coop-vec-available/), [CoopVec Vulkan spec](https://docs.vulkan.org/features/latest/features/proposals/VK_NV_cooperative_vector.html)) | Hardware tensor-core primitives in Slang's core library: `CoopMat` maps to `VK_KHR_cooperative_matrix` / WMMA; `CoopVec` maps to `VK_NV_cooperative_vector` (`spvCooperativeVectorNV`). Driver coverage is uneven and newer than Vulkan 1.2 (e.g., Lavapipe CoopMat only appeared in Mesa 26.0); SIGGRAPH 2026 course materials note cooperative vector is NVIDIA-only on Windows/Linux. | `shaders/ops/matmul.slang`, `shaders/array/linalg*.slang`, `shaders/nn/mini_llama.slang`, `shaders/nn/gguf_quant.slang`. | **Selective future fast path — not a replacement.** Keep portable tiled f32/f64 GEMM as default and fallback. `CoopVec` is not portable across AMD/Intel/Lavapipe. A capability-gated `CoopMat` fp16/bf16 prototype for neural/GGUF workloads is the only sensible experiment, and only if we add fp16/bf16 tensor paths. | Revisit when we add real fp16/bf16 GEMM or neural/GGUF workloads **and** a test device in our matrix exposes `VK_KHR_cooperative_matrix`; add a device capability probe before any kernel depends on it. |
| **[`slang.neural` / `neural.slang`](https://github.com/iveevi/neural.slang)** ([SIGGRAPH 2026 course](https://github.com/shader-slang/neural-shading-s26)) | Experimental Slang standard module for inline neural nets (MLP layers, optimizers, losses, feature grids) targeting neural shading; `iveevi/neural.slang` is a research/demo repo whose Python examples require `slangpy`, `torch`, `PyQt6`, `matplotlib`, `trimesh`, `polyscope`, etc. | Small overlap with `shaders/autodiff/*`, `pahoe.nn`, `pahoe_workloads/mini_llama.py`; different workload (tiny inline neural graphics vs transformers/MCMC/array compute). | **Watch — do not replace core.** Experimental API, NVIDIA-heavy neural-shading focus, heavy optional Python stack. Could later back an optional neural-shading recipe, not `pahoe.nn`/reference workloads/HMC. | Revisit when `slang.neural` stabilizes in a Slang release we pin and works across Vulkan vendors; check whether it fits an optional example without adding core dependencies. |
| **Slang Playground / [Slang VS Code extension](https://github.com/shader-slang/slang-vscode-extension)** / [`nvpro-samples/vk_slang_editor`](https://github.com/nvpro-samples/vk_slang_editor) | Browser Slang playground ([repo](https://github.com/shader-slang/slang-playground)); VS Code language tooling; native Vulkan live Slang editor (already credited as inspiration in `python/pahoe/editor.py`). | Authoring UX around `apps/showcase/slang_studio.py` and `pahoe.editor`. | **Docs links only — no runtime dependency.** Keep our plain-Python, headless-testable studio; point shader authors at these tools for dedicated authoring. | No code trigger; refresh links/notes if a language-server/LSP integration for our editor becomes practical. |
| **Parallel primitives proposal** ([shader-slang/slang#14027](https://github.com/shader-slang/slang/issues/14027)) | Proposal for a portable standard module of block/device scan, reduce, segmented reduce, radix sort, and stream compaction. Not yet shipped in our pinned `2026.24.2`. | `shaders/array/sort*.slang`, `scan*.slang`, `reduce*.slang`, sort/scan ops. | **Watch — keep ours.** Our kernels are wave-size portable (wave8 Lavapipe / wave64 RADV) and VVL-verified; no shipped upstream module to replace them with yet. | Revisit when the proposal lands in a pinned Slang release with Vulkan SPIR-V lowering and f32/f64/int coverage matching our conformance suites. |
| **[NVIDIA RTXNS](https://github.com/NVIDIA-RTX/RTXNS) / [RTXNTC](https://github.com/NVIDIA-RTX/RTXNTC)** | NVIDIA RTX Neural Shading SDK and Neural Texture Compression SDK (Slang/C++/D3D/Vulkan-NV, cooperative-vector oriented). | Neural shading / texture-compression adjacencies. | **Out of scope for portable core.** NVIDIA-specific; reference only if someone wants an NVIDIA neural-shading or NTC recipe. | Revisit only for an explicitly NVIDIA-targeted optional recipe; never a core dependency. |

## What we keep (and why)

| Ours | Where | Why it stays |
| --- | --- | --- |
| In-process Slang compile + reflection bridge | `csrc/pahoe_slang.{h,cpp}`, `python/pahoe/slang_rt.py` | Bundled Slang `2026.24.2`, strict pahoehoe ABI validation, JSON reflection for buffers/images/samplers/push fields, and C SDK exposure; no high-level marshal framework in the critical path. |
| Kernel authoring + keyword dispatch | `python/pahoe/kernels.py`, `Device.load_slang_source`, `pahoe.compile_kernel`, `pahoe.slang_kernel`, `pahoe.elementwise`, `pahoe.build_slang_source` | Zero-dependency pure-Slang builders, auto-grid/push inference, loud ABI errors, readable reflected signatures. |
| Minimal C11 Vulkan runtime + external memory | `csrc/pahoe_runtime.{c,h}`, vendored `vkinterop` (`csrc/third_party/vkinterop`) | Links only the system Vulkan loader; DMA-BUF + DRM modifier / `OPAQUE_FD` 2D images, `SYNC_FD`/timeline semaphores, DLPack `kDLVulkan`, and the stable C SDK. |
| Portable kernel library | `shaders/` (`array/`, `linalg/`, `sparse/`, `fft/`, `autodiff/`, `nn/`, `domains/`, image kernels) | f32/f64 coverage, wave-size portability, RADV + Lavapipe + VVL tested; independent of vendor-only tensor-core extensions. |
| Plain-Python live studio + editor helpers | `python/pahoe/editor.py`, `apps/showcase/slang_studio.py` | In-process hot compile/reflection with presets/slider hints, headless `--frames`/`--out`, stdlib `--serve` viewer; no ImGui/glfw/notebook dependency. |
| PyTorch bridge (upcoming wrappers) | `pahoe.torch_slang_op` + DLPack + planned `torch.library`/`torch.compile` wrappers | Cross-vendor Vulkan path; no CUDA or SlangPy/Slang-Torch requirement. |

> **Honesty note on the Slang binary:** published wheels bundle upstream Slang
> `2026.24.2` (compiled into `libpahoe_slang.so` + vendored support libraries); pixi/source
> builds link `shader-slang` from the dev environment. "1 dep: numpy" means one required
> **Python package** dependency; the system Vulkan loader/driver (`libvulkan.so.1`) is still
> required and Slang is shipped inside the wheel rather than installed separately.

## How to keep this page current

Review this chart when a Slang, SlangPy, `slang-rhi`, or SlangPy-torch release lands, or at
least once per pahoehoe milestone:

1. Check the source links above (GitHub releases/READMEs, PyPI metadata, Slang release notes,
   Mesa release notes for Vulkan extension coverage).
2. Update the `Last reviewed` line, version/state details, and any changed **Signals to revisit**.
3. Re-run the decision rules against each project; only change implementation if a project
   passes all of them. Record any adoption/rejection decision in [`CHANGELOG.md`](../CHANGELOG.md)
   and the relevant design/standards doc.
4. Add a row to the review log below.
5. Verify docs with `pixi run python scripts/check_docs_sync.py` and `pixi run lint`.

## Review log

| Date | pahoehoe commit / Slang pin | Sources checked | Outcome |
| --- | --- | --- | --- |
| 2026-12-28 | `f30ab72` / Slang `2026.24.2` | PyPI metadata (SlangPy `0.43.1`, slang-torch `1.3.22`), GitHub READMEs (SlangPy, slang-torch, slang-rhi, `neural.slang`, `neural-shading-s26`), `slang-rhi` API status table, Slang CoopVec docs/blog, issue #14027, Mesa release notes | Initial chart. No core changes or new dependencies. Keep our bridge/runtime/kernels; SlangPy/slang-torch/Playground/VS Code become optional docs links; `CoopMat` recorded as a future capability-gated fp16/bf16 experiment only; `CoopVec` noted as NVIDIA-only. |
