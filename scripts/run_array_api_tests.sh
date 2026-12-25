#!/usr/bin/env bash
# Run the official Python Array API conformance suite against pahoe.array_api.
# Usage: scripts/run_array_api_tests.sh [pytest args...]
# Env: PYTHON=python, ARRAY_API_TESTS_VERSION=2023.12, ARRAY_API_TESTS_DIR=..., ARRAY_API_TESTS_DEPS=...
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
TESTS_DIR="${ARRAY_API_TESTS_DIR:-/tmp/pahoe-array-api-tests}"
DEPS_DIR="${ARRAY_API_TESTS_DEPS:-/tmp/pahoe-array-api-deps}"
VERSION="${ARRAY_API_TESTS_VERSION:-2023.12}"

if [ ! -d "$TESTS_DIR/.git" ]; then
  git clone --depth 1 https://github.com/data-apis/array-api-tests.git "$TESTS_DIR"
fi
(cd "$TESTS_DIR" && git submodule update --init --depth 1)

mkdir -p "$DEPS_DIR"
"$PYTHON" -m pip install --quiet --disable-pip-version-check --target "$DEPS_DIR" \
  pytest-json-report 'hypothesis>=6.151.0' 'ndindex>=1.8'

if [ "$#" -eq 0 ]; then
  set -- array_api_tests --max-examples=2 --disable-deadline -q
fi

cd "$TESTS_DIR"
PYTHONPATH="$DEPS_DIR:$TESTS_DIR${PYTHONPATH:+:$PYTHONPATH}" \
  ARRAY_API_TESTS_MODULE=pahoe.array_api \
  ARRAY_API_TESTS_VERSION="$VERSION" \
  "$PYTHON" -m pytest "$@"
