# Upstream Slang Reproducers (`repros/`)

Whenever a Slang generic, `interface`, subgroup operation, or `[Differentiable]`
shader triggers a compiler bug, crash, or confusing diagnostic, drop a minimal
standalone `.slang` snippet and exact `slangc` invocation here.

## Template for each repro

Create `repros/<short_issue_slug>/` containing:
- `repro.slang` — minimal self-contained shader (<50 lines)
- `run.sh` — exact `slangc` command + flags
- `NOTES.md` — `slangc -v` version, expected vs. actual output, and upstream
  `shader-slang/slang` issue/PR link if filed.
