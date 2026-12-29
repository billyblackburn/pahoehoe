# pahoehoe native runtime (`csrc/`)

[Back to README](../README.md) · [Programming model & ABI](../docs/standards/pahoe-programming-model.md) ·
[Shaders](../shaders/README.md) · [Tests](../tests/README.md)

This directory contains the small native core behind the Python package: a C11 Vulkan compute
runtime, an optional C++17 in-process Slang compiler/reflection bridge, and the vendored
`vkinterop` external-memory helper library. Python talks to them through `ctypes`; `numpy` remains
the only required Python dependency.

## Files

| File | Role |
| --- | --- |
| `pahoe_runtime.c` / `.h` | C11 Vulkan runtime exposed as `libpahoe.so`: device enumeration and capability probes, buffer lifecycle/pooling/staging, host upload/download, kernel pipeline creation, batched dispatch (up to 256 queued dispatches with compute barriers), push constants, memory stats, zero-copy DLPack/`kDLVulkan` external-buffer + semaphore hooks, `PahoeImage` 2D external images (`DMA_BUF` + DRM modifier / `OPAQUE_FD`, multi-plane NV12, GPU copies), and M1 image/sampler descriptors (`PahoeSampler`, versioned `pahoe_kernel_create_ex`/`pahoe_dispatch_resources`) |
| `pahoe_slang.cpp` / `.h` | C ABI bridge exposed as `libpahoe_slang.so`: compiles Slang source to SPIR-V in-process, reflects threadgroup size/buffers/images/samplers/push fields/user attributes to JSON, and supports generic link-time specialization plus optimization levels (`0=none`…`3=maximal`) |
| `pahoe_bindings.h` | Shared strict ABI constants: descriptor set `0`, `PAHOE_MAX_BUFFERS = 8`, `PAHOE_MAX_PUSH_BYTES = 128` |
| `third_party/vkinterop/` | Vendored [`vkinterop`](https://github.com/billyblackburn/vkinterop) `0.3.0` (upstream `46c9333`): pure-C Vulkan external memory/semaphore helpers (`OPAQUE_FD`, `DMA_BUF`, timeline/`SYNC_FD` semaphores, multi-plane DRM modifiers) |
| `CMakeLists.txt` | Build/install rules for `libpahoe.so`, optional `libpahoe_slang.so`, and installed `pahoe/_shaders/` |

## Public C SDK (`pahoe.h`)

Standalone CMake builds install a stable C11 SDK for non-Python consumers:

- `<prefix>/include/pahoe/pahoe.h` — umbrella C11 header (includes `pahoe_runtime.h`,
  `pahoe_slang.h`, `pahoe_bindings.h`; defines `PAHOE_VERSION_MAJOR/MINOR/PATCH/STRING`)
- `<prefix>/include/pahoe/pahoe.hpp` — header-only C++20 RAII wrapper (`pahoe::Device`,
  `Buffer`, `Image`, `Sampler`, `Semaphore`, `Kernel`, `UniqueFd`, `CompiledSlang`, `std::span`
  transfers, scoped enums, `pahoe::Error` exceptions)
- `<prefix>/${CMAKE_INSTALL_LIBDIR}/libpahoe.so` — Vulkan runtime C API
- `<prefix>/${CMAKE_INSTALL_LIBDIR}/libpahoe_slang.so` — optional in-process Slang bridge
- `<prefix>/${CMAKE_INSTALL_LIBDIR}/cmake/pahoe/` — `pahoeConfig.cmake` +
  `pahoeTargets.cmake` exporting `pahoe::pahoe`, `pahoe::pahoe_cpp` (header-only C++20
  `INTERFACE` target), and `pahoe::pahoe_slang`
- `<prefix>/${CMAKE_INSTALL_LIBDIR}/pkgconfig/pahoe.pc` — pkg-config metadata

```bash
cmake -S csrc -B build-c-sdk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/usr/local -DPAHOE_BUILD_C_SDK=ON
cmake --build build-c-sdk --parallel
cmake --install build-c-sdk

# C consumer
cc app.c $(pkg-config --cflags --libs pahoe) -o app
# or: find_package(pahoe CONFIG REQUIRED); target_link_libraries(app PRIVATE pahoe::pahoe pahoe::pahoe_slang)

# C++20 consumer (header-only RAII wrapper)
c++ -std=c++20 app.cpp $(pkg-config --cflags --libs pahoe) -o app
# or: find_package(pahoe CONFIG REQUIRED); target_link_libraries(app PRIVATE pahoe::pahoe_cpp pahoe::pahoe_slang)
```

`PAHOE_BUILD_C_SDK` defaults to `ON` for standalone CMake builds and is bypassed for
`SKBUILD` Python wheel/editable installs (libraries stay in the `pahoe/` Python package as
before). `PAHOE_BUILD_C_EXAMPLES` also builds `pahoe_c_smoke` from [`examples/c/smoke.c`](../examples/c/smoke.c),
which dispatches a Slang SSBO kernel, roundtrips a 2D external image through `PahoeImage` /
`pahoe_image_*`, and runs a `Texture2D` + `SamplerState` → `RWTexture2D` M1 image kernel via
`pahoe_kernel_create_ex` / `pahoe_dispatch_resources` (`<pahoe/pahoe.h>`), `pahoe_c_arrow_example`
from [`examples/c/arrow_c_data.c`](../examples/c/arrow_c_data.c) demonstrating zero-copy Arrow
C Data Interface `ArrowSchema`/`ArrowArray` handoff through a Slang kernel (offset + validity
bitmap + metadata preservation, verified by optional PyArrow import), and `pahoe_cpp_smoke`
from [`examples/cpp/smoke.cpp`](../examples/cpp/smoke.cpp) exercising `<pahoe/pahoe.hpp>`, and
`pahoe_cpp_nv12_dmabuf_pipeline` from
[`examples/cpp/nv12_dmabuf_pipeline.cpp`](../examples/cpp/nv12_dmabuf_pipeline.cpp) (two-context
multi-plane NV12 `DMA_BUF` + `SYNC_FD` BT.709 `NV12 -> RGBA32F -> NV12` media pipeline). The
install/consumer smoke test is `tests/test_c_sdk.py`; see [`examples/c/README.md`](../examples/c/README.md),
[`examples/cpp/README.md`](../examples/cpp/README.md), and
[`examples/rust/README.md`](../examples/rust/README.md) for build instructions and conda-linker notes.

## Build and install

From the repository root, using the pinned pixi environment:

```bash
pixi run build             # cmake -S csrc -B build -G Ninja && cmake --build build --parallel
pixi run install-editable  # pip install --no-build-isolation --no-deps -e .
```

`CMakeLists.txt` locates `libvulkan.so.1`/headers on Debian/Ubuntu, conda-forge, Arch/SteamOS, and
aarch64 layouts (or accepts `-DVulkan_LIBRARY=...`). `libpahoe_slang.so` is built automatically
when both `slang.h` and `libslang-compiler.so` are found (the pixi environment provides
`shader-slang`); without it, inline kernels can still fall back to the external `slangc` CLI, which
provides parsed reflection but not user attributes or link-time specialization.

Runtime library lookup order:

- `libpahoe.so`: `PAHOE_LIB` override → package directory → `build/` → `csrc/build/`.
- `libpahoe_slang.so`: `PAHOE_SLANG_LIB` override → package directory → `build/` → `csrc/build/`.

## Runtime contract highlights

- **One device/buffer model:** every buffer and kernel belongs to exactly one `pahoe.Device`;
  cross-device use fails loudly instead of silently migrating.
- **Strict ABI:** every kernel uses set 0, contiguous storage-buffer bindings `0..N-1`, and
  `<= 128` bytes of push constants; violations fail at pipeline creation.
- **Lazy batching:** dispatches append to a reusable command buffer with compute-to-compute barriers
  and flush on download, `sync()`, `flush_sync()`, or batch limit (256). `PAHOE_TRACE=1` logs
  dispatches and transfers.
- **Capability gates:** `shaderFloat64`, `shaderInt64`, and external memory/semaphore/image
  features are probed from `Device.info()` / `Device.capabilities()` and raise explicitly when
  unavailable.
- **External 2D images (`PahoeImage`, M0) and M1 image/sampler kernels:** wraps vendored
  `vkinterop` image create/import/export (DMA-BUF + DRM format modifiers, `OPAQUE_FD`, multi-plane
  NV12 plane layouts) with synchronous per-plane GPU copies to/from `PahoeBuffer` and loud
  validation; `VK_EXT_image_drm_format_modifier` is enabled conditionally when advertised.
  M1 adds `PahoeSampler`, lazy per-plane `VkImageView`s (NV12 `MUTABLE_FORMAT` + view format
  list), and the versioned `pahoe_kernel_create_ex`/`pahoe_dispatch_resources` manifest for
  mixed SSBO/sampled-image/storage-image/sampler descriptors; legacy SSBO-only kernels unchanged.
- **Validation:** set `PAHOE_VALIDATION=1` to enable `VK_LAYER_KHRONOS_validation`; tests run with
  validation enabled on RADV and Lavapipe (`pixi run test-vvl`, `pixi run test-lavapipe`).

## Changing native code

- Keep the C11 runtime dependency-free beyond Vulkan and the vendored `vkinterop`; keep C++17
  bridge dependencies limited to Slang's compiler library.
- Update matching `ctypes` signatures in [`python/pahoe/runtime.py`](../python/pahoe/runtime.py)
  and [`python/pahoe/slang_rt.py`](../python/pahoe/slang_rt.py) whenever C function signatures or
  struct layouts change.
- Add/extend tests for both hardware (RADV/NVIDIA) and CPU Lavapipe; verify both Linux `x86_64`
  and `aarch64` portability.
- Avoid adding Python runtime dependencies or changing the strict binding ABI. External-memory
  interop belongs in vendored `vkinterop` (keep `vkinterop` itself a small pure-C library; Python
  demos stay in [`examples/integrations/`](../examples/integrations/)).
