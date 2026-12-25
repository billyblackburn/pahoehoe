# Standards & interoperability

`pahoehoe` keeps one `pahoe.Array` and one Vulkan/Slang runtime, with conformance-tested
surfaces for the Python data ecosystem:

- [`array-api.md`](array-api.md) — Python Array API 2023.12 namespace, baseline, gap checklist.
- [`dlpack.md`](dlpack.md) — DLPack protocol (CPU-staged today; Vulkan `kDLVulkan` scaffold + roadmap).
- [`arrow-c-data.md`](arrow-c-data.md) — Arrow C Data Interface / `pahoe.arrow` notes.
- [`numpy-protocol.md`](numpy-protocol.md) — NEP-13 / NEP-18 NumPy compatibility layer.

Conformance tests live under `tests/conformance/`; see `tests/conformance/README.md`.
