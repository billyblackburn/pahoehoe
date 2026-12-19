# Parentheses silently suppress `E40009` / `E40010` float-literal overflow/underflow warnings

- **Compiler version:** `slangc 2026.14` (Linux x86_64, conda-forge)
- **Targets affected:** All tested targets (`-target spirv -emit-spirv-directly`, `-target hlsl`, `-target glsl`), both `float` and `double`
- **Upstream issue:** https://github.com/shader-slang/slang/issues/15324 (filed 2026-12-18)
- **Upstream triage (2026-12-19):** reproduced by `nv-slang-bot` as a frontend parser bug, not the checker ([analysis](https://github.com/shader-slang/slang/issues/15324#issuecomment-7858647862)). Parentheses are probed through `tryParseExpression`, which parses the inner expression into a throwaway diagnostic sink and discards buffered parse-time warnings when the probe succeeds. Recommended fix: forward the probe sink's diagnostics to the real sink on success (~10–20 lines in `tryParseExpression`); awaiting maintainer sign-off/label.

## GitHub Issue

**Title:** `Parenthesizing an expression silently suppresses E40009/E40010 float-literal overflow/underflow warnings`

**Body:**

### Summary

Wrapping an expression containing an out-of-range unsuffixed floating-point literal in parentheses `(...)` completely suppresses `warning[E40009]` (floating-point literal unrepresentable, converted to `inf`) and `warning[E40010]` (floating-point literal too small, converted to `0`). The literal still silently overflows to `+inf` or underflows to `0.0`.

This is especially hazardous in `double` expressions such as `(v > 1.7976931348623157e308) ? ... : ...`, where forgetting the `L` suffix silently turns a `DBL_MAX` check into `v > +inf` (always false) with zero compiler diagnostics.

### Minimal Reproducer

```slang
RWStructuredBuffer<double> x;
RWStructuredBuffer<double> out_buf;

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    double v = x[tid.x];

    // Unparenthesized: emits warning[E40009] and warning[E40010]
    double a = 1.7976931348623157e308;
    double b = 1e-100;

    // Parenthesized: completely silent! Still overflows to +inf / underflows to 0.0
    double c = (1.7976931348623157e308);
    double d = (1e-100);
    bool cmp = (v > 1.7976931348623157e308); // silently becomes (v > +inf) == false

    out_buf[tid.x] = a + b + c + d + (cmp ? 1.0L : 0.0L);
}
```

### Command

```bash
slangc repro.slang -target spirv -emit-spirv-directly -O0 -entry main -stage compute -o out.spv
# Also reproduces identically with:
# slangc repro.slang -target hlsl -entry main -stage compute -o out.hlsl
# slangc repro.slang -target glsl -entry main -stage compute -o out.glsl
```

### Actual Output (`slangc 2026.14`)

Only the two unparenthesized lines warn; lines 18–20 produce no diagnostics at all:

```text
warning[E40009]: floating-point literal unrepresentable
   ╭╼ repro.slang:14:16
   │
14 │ double a = 1.7976931348623157e308;
   │            ━━━━━━━━━━━━━━━━━━━━━━ float literal '1.7976931348623157e308' unrepresentable, converted to 'inf'
───╯
warning[E40010]: floating-point literal too small
   ╭╼ repro.slang:15:16
   │
15 │ double b = 1e-100;
   │            ━━━━━━ '1e-100' is smaller than the smallest representable value for type float, converted to '0'
───╯
```

And `spirv-dis out.spv` confirms the parenthesized comparison still uses `+inf`:

```text
%double_0x1p_1024 = OpConstant %double 0x1p+1024
              %31 = OpFOrdGreaterThan %bool %v %double_0x1p_1024
```

### Expected Behavior

Parenthesizing an expression should not suppress `E40009` / `E40010`. Lines 18, 19, and 20 should emit the same warnings as lines 14 and 15 (it looks like the literal-range diagnostic visitor does not recurse into parenthesized expressions).

### Workaround

Suffix double literals explicitly with `L` (e.g., `1.7976931348623157e308L`), or inspect IEEE-754 bits via `bit_cast<uint64_t>(v)`.
