# pahoehoe Rust FFI crate (`pahoe-rs`)

[Back to README](../../README.md) · [Native runtime & C SDK](../../csrc/README.md) ·
[C example](../c/README.md) · [C++20 example](../cpp/README.md)

A minimal, zero-dependency Rust FFI crate (`edition = 2021`, empty `[dependencies]`) wrapping
`libpahoe.so` and (under the default `slang` feature) `libpahoe_slang.so`.

Every handle (`Buffer`, `Image`, `Sampler`, `Semaphore`, `Kernel`) retains an `Arc` to the
underlying `PahoeContext`, so dropping `Device` before child handles is memory-safe in safe
Rust. External handles (`DMA_BUF`, `OPAQUE_FD`, `SYNC_FD`) are owned by `std::os::fd::OwnedFd`.

## Build & run

`build.rs` locates `libpahoe.so` via:
1. `PAHOE_LIB_DIR` (explicit directory containing `libpahoe.so`)
2. `pkg-config --libs-only-L pahoe`
3. Repo-relative `../../build`, `../../csrc/build`, or `../../python/pahoe`

```bash
# Default (with in-process Slang bridge, links libpahoe + libpahoe_slang)
cargo test --manifest-path examples/rust/Cargo.toml
cargo run  --manifest-path examples/rust/Cargo.toml --example smoke

# Runtime-only (no libpahoe_slang.so required, precompiled SPIR-V / buffers / images)
cargo test --manifest-path examples/rust/Cargo.toml --no-default-features
cargo run  --manifest-path examples/rust/Cargo.toml --no-default-features --example runtime_only
```

To link against an installed C SDK prefix:

```bash
PAHOE_LIB_DIR="$PWD/.sdk/lib" cargo run --manifest-path examples/rust/Cargo.toml --example smoke
```

The automated test runner (covering both default and `--no-default-features` with
`RUSTFLAGS="-D warnings"`) is [`tests/test_c_sdk.py`](../../tests/test_c_sdk.py).
