# SPIR-V: `double` transcendentals emit invalid `GLSL.std.450` `OpExtInst %double`

- **Compiler version:** `slangc 2026.14` (Linux x86_64, conda-forge)
- **Upstream issue:** https://github.com/shader-slang/slang/issues/14061 (already filed upstream)

## Verified matrix (`slangc 2026.14 -target spirv -emit-spirv-directly -O0`)

- **Fail `spirv-val`** (`GLSL.std.450 <Op>: expected Result Type to be a 16 or 32-bit scalar or vector float type`):
  `log`, `log2`, `log10`, `exp`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `pow`
- **Pass `spirv-val`:**
  - `sqrt`, `rsqrt` (natively permitted for 64-bit float in `GLSL.std.450`)
  - `exp2` — **note:** `slangc` already emits `OpFConvert %float` → `Exp2` → `OpFConvert %double` for `exp2(double)` (losing double precision, but producing valid SPIR-V).

## Workaround in `pahoehoe`

Implemented IEEE-754 `double` `log_f64` directly in Slang using `bit_cast<uint64_t>` range reduction + odd-power series in `shaders/arrow/features.slang` (`< 1e-14` relative error, VVL-clean on RADV and Lavapipe).
