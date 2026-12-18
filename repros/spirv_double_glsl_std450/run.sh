#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== slangc version ==="
slangc -v

slangc "$DIR/repro.slang" -target spirv -emit-spirv-directly -O0 -entry main -stage compute -o /tmp/double_log_repro.spv
echo "=== slangc exited 0; running spirv-val ==="
spirv-val /tmp/double_log_repro.spv || true
rm -f /tmp/double_log_repro.spv
