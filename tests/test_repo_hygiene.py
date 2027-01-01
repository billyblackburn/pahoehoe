"""Repository hygiene checks for upstream/packaging consistency."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _project_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"', text, re.MULTILINE)
    assert match, "version not found in pyproject.toml"
    return match.group(1)


def test_version_fields_are_in_sync():
    version = _project_version()

    def expect(rel: str, pattern: str) -> None:
        text = (ROOT / rel).read_text(encoding="utf-8")
        match = re.search(pattern, text, re.MULTILINE)
        assert match, f"version pattern not found in {rel}"
        assert match.group(1) == version, f"{rel} version {match.group(1)} != {version}"

    expect("pixi.toml", r'^version = "([^"]+)"')
    expect("csrc/CMakeLists.txt", r"project\(pahoe VERSION ([^\s]+)")
    expect("csrc/include/pahoe/pahoe.h", r'PAHOE_VERSION_STRING "([^"]+)"')
    expect("examples/rust/Cargo.toml", r'^version = "([^"]+)"')
    expect("python/pahoe/__init__.py", r'value = "([^"]+)"')


def test_license_metadata_and_notices_exist():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = "MIT"' in pyproject
    assert "license-files" in pyproject
    for rel in (
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "LICENSES/Slang-LICENSE.txt",
        "LICENSES/cmark-gfm-COPYING.txt",
        "LICENSES/miniz-LICENSE.txt",
        "LICENSES/lz4-LICENSE.txt",
        "LICENSES/GPL-3.0-or-later.txt",
        "LICENSES/GCC-RUNTIME-LIBRARY-EXCEPTION.txt",
        "csrc/third_party/vkinterop/LICENSE",
    ):
        path = ROOT / rel
        assert path.is_file() and path.stat().st_size > 0, f"missing license file: {rel}"
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    for name in ("Slang", "cmark-gfm", "miniz", "LZ4", "vkinterop", "numpy"):
        assert name in notices, f"{name} missing from THIRD_PARTY_NOTICES.md"


def test_no_hardcoded_developer_home_paths():
    suffixes = {".py", ".md", ".sh", ".toml", ".cmake", ".txt", ".yml", ".yaml"}
    skip_dirs = {".git", ".pixi", "build", "dist", "wheelhouse", ".hypothesis", ".pytest_cache", ".ruff_cache"}
    bad = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in suffixes:
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "/home/" + "deck" in text:
            bad.append(str(path.relative_to(ROOT)))
    assert not bad, f"hardcoded developer home paths found: {bad}"


def test_precompiled_bundle_packaging_config_in_sync():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'sdist.include = [' in pyproject
    assert '"python/pahoe/_spv/manifest.json"' in pyproject
    assert '"python/pahoe/_spv/spv/*.spv"' in pyproject
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "python/pahoe/_spv/" in gitignore
    pixi = (ROOT / "pixi.toml").read_text(encoding="utf-8")
    assert "test-lavapipe-bundle" in pixi
    assert "scripts/precompile_builtin_spv.py" in pixi
