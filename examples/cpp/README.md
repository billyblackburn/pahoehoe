# pahoehoe C++20 SDK example

[Back to README](../../README.md) · [Native runtime & C SDK](../../csrc/README.md) ·
[C SDK example](../c/README.md)

[`smoke.cpp`](smoke.cpp) is a minimal consumer of the header-only C++20 RAII wrapper
`<pahoe/pahoe.hpp>`. It covers `Device`, `Buffer` (`std::span` / `std::vector` transfers and
bounds checks), `Kernel` (legacy SSBO + M1 image/sampler manifest), `Image` (`UniqueFd`
external export/import roundtrip), `Sampler`, capability-gated external buffers and `SYNC_FD`
semaphores, and exception-based error handling (`pahoe::Error`).

## Build and install the SDK

```bash
pixi run bash -c '
  cmake -S csrc -B build-c-sdk -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PWD/.sdk" -DPAHOE_BUILD_C_SDK=ON
  cmake --build build-c-sdk --parallel
  cmake --install build-c-sdk
'
```

## CMake consumer (with in-process Slang)

```cmake
cmake_minimum_required(VERSION 3.20)
project(my_pahoe_cpp_app CXX)

find_package(pahoe CONFIG REQUIRED)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE pahoe::pahoe_cpp pahoe::pahoe_slang)
```

```bash
cmake -S . -B build-app -G Ninja -DCMAKE_PREFIX_PATH="$PWD/.sdk"
cmake --build build-app
./build-app/my_app
```

## Runtime-only consumer (precompiled SPIR-V, no Slang)

Link only `pahoe::pahoe_cpp` — `<pahoe/pahoe.hpp>` only references `libpahoe_slang.so` if you
call `compile_slang`, `try_compile_slang`, `Device::compile_kernel`, or
`Device::compile_kernel_ex`:

```cmake
target_link_libraries(my_app PRIVATE pahoe::pahoe_cpp)
```

## pkg-config / direct compiler

```bash
export PKG_CONFIG_PATH="$PWD/.sdk/lib/pkgconfig:$PWD/.sdk/lib64/pkgconfig"
c++ -std=c++20 -Wall -Wextra -Wpedantic smoke.cpp $(pkg-config --cflags --libs pahoe) -o pahoe_cpp_smoke
./pahoe_cpp_smoke
```

Conda toolchain note: pass `-Wl,--allow-shlib-undefined` when linking with conda's cross-linker
if it does not search system Vulkan/glibc directories. For Rust consumers, see
[`examples/rust/README.md`](../rust/README.md). The automated C + C++20 + Rust install/consumer
suite is [`tests/test_c_sdk.py`](../../tests/test_c_sdk.py).
