# Third-party notices

`pahoehoe` is distributed under the MIT License (see [`LICENSE`](LICENSE)).

Binary wheels and standalone SDK builds bundle or link the following third-party components:

| Component | License | License text |
| --- | --- | --- |
| Slang compiler/runtime (`libslang-compiler`, v2026.24.2) | Apache-2.0 WITH LLVM-exception | [`LICENSES/Slang-LICENSE.txt`](LICENSES/Slang-LICENSE.txt) |
| cmark-gfm (Slang runtime dependency) | BSD-2-Clause | [`LICENSES/cmark-gfm-COPYING.txt`](LICENSES/cmark-gfm-COPYING.txt) |
| miniz (Slang runtime dependency) | MIT | [`LICENSES/miniz-LICENSE.txt`](LICENSES/miniz-LICENSE.txt) |
| LZ4 (Slang runtime dependency) | BSD-2-Clause | [`LICENSES/lz4-LICENSE.txt`](LICENSES/lz4-LICENSE.txt) |
| GCC libstdc++ runtime (where bundled) | GPL-3.0-or-later WITH GCC Runtime Library Exception 3.1 | [`LICENSES/GPL-3.0-or-later.txt`](LICENSES/GPL-3.0-or-later.txt), [`LICENSES/GCC-RUNTIME-LIBRARY-EXCEPTION.txt`](LICENSES/GCC-RUNTIME-LIBRARY-EXCEPTION.txt) |
| vendored `vkinterop` | MIT | [`csrc/third_party/vkinterop/LICENSE`](csrc/third_party/vkinterop/LICENSE) |

`numpy` (BSD-3-Clause) is the sole required Python runtime dependency and is not bundled with `pahoehoe`. The Vulkan loader (`libvulkan.so.1`, Apache-2.0) is provided by the system and is not bundled. Other optional integrations import their own dependencies lazily at runtime; see the package metadata for optional extras.

Release wheels carry these notices in `*.dist-info/licenses/`; standalone CMake installs place them under `share/licenses/pahoe/`.
