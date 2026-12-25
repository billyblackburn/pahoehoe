# Upstream Slang reproducers (`repros/`)

Whenever a Slang generic, `interface`, subgroup operation, or `[Differentiable]`
shader triggers a compiler bug, crash, or confusing diagnostic, drop a minimal
standalone `.slang` snippet and exact `slangc` invocation here.

## Existing repros

- [`paren_silences_float_literal_warnings/`](paren_silences_float_literal_warnings/) —
  parentheses silently suppress `E40009` / `E40010` float-literal overflow/underflow warnings
  ([upstream issue #15324](https://github.com/shader-slang/slang/issues/15324)).
- [`spirv_double_glsl_std450/`](spirv_double_glsl_std450/) — SPIR-V backend emits invalid
  `GLSL.std.450` `OpExtInst %double` for `double` transcendentals
  ([upstream issue #14061](https://github.com/shader-slang/slang/issues/14061)).

## Template for each repro

Create `repros/<short_issue_slug>/` containing:

- `repro.slang` — minimal self-contained shader (<50 lines)
- `run.sh` — exact `slangc` command + flags
- `NOTES.md` — `slangc -v` version, expected vs. actual output, and upstream
  `shader-slang/slang` issue/PR link if filed
