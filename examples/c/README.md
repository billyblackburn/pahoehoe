# pahoehoe C SDK example

[Back to README](../../README.md) · [Native runtime & C SDK](../../csrc/README.md) ·
[Integration guide](../integrations/README.md)

[`smoke.c`](smoke.c) is a minimal consumer of the public `<pahoe/pahoe.h>` C SDK. It compiles a
Slang scale kernel in-process through `libpahoe_slang.so`, creates two Vulkan buffers, dispatches
a compute pipeline, flushes, downloads, and verifies the output. It then exercises the
`PahoeImage` M0 surface: creates an external 2D `rgba8` image, GPU-copies a buffer into it,
exports/imports the external image handle, copies it back into a buffer, and verifies pixel and
metadata parity (`pahoe_image_create`, `pahoe_image_export`, `pahoe_image_import`,
`pahoe_image_copy_from_buffer`, `pahoe_image_copy_to_buffer`). Finally it compiles and dispatches
an M1 image kernel (`Texture2D<float4>` + `SamplerState` → `RWTexture2D<float4>`) through
`pahoe_kernel_create_ex` / `pahoe_dispatch_resources` and verifies normalized sampled output.

## Build and run

The standalone CMake build installs the public C SDK (headers, `libpahoe.so`,
`libpahoe_slang.so` when Slang is present, CMake package, and pkg-config file) under
`CMAKE_INSTALL_PREFIX`:

```bash
pixi run bash -c '
  cmake -S csrc -B build-c-sdk -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PWD/.sdk" -DPAHOE_BUILD_C_SDK=ON
  cmake --build build-c-sdk --parallel
  cmake --install build-c-sdk
'
```

### CMake consumer

```cmake
cmake_minimum_required(VERSION 3.20)
project(my_pahoe_app C)

find_package(pahoe CONFIG REQUIRED)
add_executable(my_app main.c)
target_link_libraries(my_app PRIVATE pahoe::pahoe pahoe::pahoe_slang)
```

```bash
cmake -S . -B build-app -G Ninja -DCMAKE_PREFIX_PATH="$PWD/.sdk"
cmake --build build-app
./build-app/my_app
```

### pkg-config / direct compiler

```bash
export PKG_CONFIG_PATH="$PWD/.sdk/lib/pkgconfig:$PWD/.sdk/lib64/pkgconfig"
cc main.c $(pkg-config --cflags --libs pahoe) -o my_app
./my_app
```

If `libpahoe_slang.so` was not built (no Slang compiler available), link only `-lpahoe` and
compile kernels ahead of time; the C runtime API is independent of the Slang bridge.

Conda toolchain note: when linking an executable with conda's cross-linker, pass
`-Wl,--allow-shlib-undefined` (or build with the system compiler) if it does not search the
system Vulkan/glibc directories; the shared libraries resolve their own `DT_NEEDED` dependencies
at runtime.

A standalone build example is also built in the build tree as `pahoe_c_smoke` when
`PAHOE_BUILD_C_EXAMPLES=ON` (default for non-wheel builds). For C++20 consumers, see the
header-only RAII wrapper `<pahoe/pahoe.hpp>` (`pahoe::pahoe_cpp`) and
[`examples/cpp/README.md`](../cpp/README.md). The automated install/consumer check
is [`tests/test_c_sdk.py`](../../tests/test_c_sdk.py).
