#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== slangc version ==="
slangc -v

echo "=== HLSL target (reproduces on SPIR-V, HLSL, GLSL) ==="
slangc "$DIR/repro.slang" -target hlsl -entry main -stage compute -o /tmp/paren_repro.hlsl

echo "=== SPIR-V target ==="
slangc "$DIR/repro.slang" -target spirv -emit-spirv-directly -O0 -entry main -stage compute -o /tmp/paren_repro.spv
if command -v spirv-dis >/dev/null 2>&1; then
    echo "=== Emitted double constants (note 0x1p+1024 == +inf) ==="
    spirv-dis /tmp/paren_repro.spv | grep -E "OpConstant|FOrdGreaterThan"
fi
rm -f /tmp/paren_repro.hlsl /tmp/paren_repro.spv
