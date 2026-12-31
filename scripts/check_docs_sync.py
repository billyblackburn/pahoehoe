#!/usr/bin/env python3
"""Validate SVG XML, doc/SVG stat parity, and relative markdown links."""

from __future__ import annotations

import ast
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SVGS = (
    ROOT / "docs/assets/hero.svg",
    ROOT / "docs/assets/architecture.svg",
    ROOT / "docs/assets/roadmap.svg",
    ROOT / "docs/assets/social-preview.svg",
)
MD_FILES = (
    ROOT / "README.md",
    ROOT / "AGENTS.md",
    ROOT / "CONTRIBUTING.md",
    ROOT / "CHANGELOG.md",
    ROOT / "THIRD_PARTY_NOTICES.md",
    *sorted((ROOT / "docs").rglob("*.md")),
    *sorted((ROOT / "examples").rglob("*.md")),
    *sorted((ROOT / "tests/conformance").rglob("*.md")),
    ROOT / "repros/README.md",
    ROOT / "csrc/README.md",
    ROOT / "shaders/README.md",
    ROOT / "tests/README.md",
    ROOT / "benchmarks/README.md",
    ROOT / "apps/README.md",
    ROOT / "scripts/README.md",
    ROOT / "python/pahoe_workloads/README.md",
)

_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_CHECK_DONE_RE = re.compile(r"^- \[[xX]\] ", re.MULTILINE)
_CHECK_TODO_RE = re.compile(r"^- \[ \] ", re.MULTILINE)
_RATIO_RE = re.compile(r"\b(\d+)\s*/\s*(\d+)\s+done\b")


def check_svg_xml(errors: list[str]) -> dict[Path, str]:
    texts: dict[Path, str] = {}
    for svg in SVGS:
        try:
            ET.parse(svg)
            texts[svg] = svg.read_text(encoding="utf-8")
        except Exception as exc:
            errors.append(f"Invalid SVG XML in {svg.relative_to(ROOT)}: {exc}")
    return texts


def check_roadmap_counts(svg_texts: dict[Path, str], errors: list[str]) -> None:
    standards_readme = (ROOT / "docs/standards/README.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    done = len(_CHECK_DONE_RE.findall(standards_readme))
    todo = len(_CHECK_TODO_RE.findall(standards_readme))
    total = done + todo
    if total == 0:
        errors.append("No checklist items found in docs/standards/README.md")
        return

    expected = (done, total)
    roadmap_svg = ROOT / "docs/assets/roadmap.svg"
    roadmap_text = svg_texts.get(roadmap_svg, "")
    rm_matches = [(int(a), int(b)) for a, b in _RATIO_RE.findall(roadmap_text)]
    if expected not in rm_matches:
        errors.append(
            f"roadmap.svg done count mismatch: expected {done} / {total} done, found {rm_matches or 'none'}"
        )

    rd_matches = [(int(a), int(b)) for a, b in _RATIO_RE.findall(readme)]
    if expected not in rd_matches:
        errors.append(
            f"README.md done count mismatch: expected {done} / {total} done, found {rd_matches or 'none'}"
        )


def check_array_api_baseline(svg_texts: dict[Path, str], errors: list[str]) -> None:
    baseline = "1496"
    targets = (
        ROOT / "README.md",
        ROOT / "docs/standards/README.md",
        ROOT / "docs/assets/hero.svg",
        ROOT / "docs/assets/architecture.svg",
        ROOT / "docs/assets/roadmap.svg",
        ROOT / "docs/assets/social-preview.svg",
    )
    for path in targets:
        text = svg_texts[path] if path in svg_texts else path.read_text(encoding="utf-8")
        if baseline not in text:
            errors.append(f"Array API baseline '{baseline}' missing from {path.relative_to(ROOT)}")


def check_relative_links(errors: list[str]) -> None:
    for md in MD_FILES:
        text = md.read_text(encoding="utf-8")
        # Ignore fenced code blocks so regex examples aren't treated as links.
        stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for raw_target in _LINK_RE.findall(stripped):
            target = raw_target.strip().split()[0]
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_path = target.split("#", 1)[0].split("?", 1)[0]
            if not rel_path:
                continue
            resolved = (md.parent / rel_path).resolve()
            if not resolved.exists():
                errors.append(f"Broken relative link in {md.relative_to(ROOT)}: {raw_target}")


_FENCED_PY_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)


def check_qualified_imports(errors: list[str]) -> int:
    """Enforce module-qualified `pahoe` imports in examples/, apps/, and fenced docs snippets."""
    py_files = [
        *sorted((ROOT / "examples").rglob("*.py")),
        *sorted((ROOT / "apps").rglob("*.py")),
    ]
    for path in py_files:
        rel = path.relative_to(ROOT)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            errors.append(f"Syntax error while checking imports in {rel}: {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("pahoe."):
                errors.append(
                    f"Bare submodule import in {rel}:{node.lineno}: 'from {node.module} import ...' "
                    "(use 'from pahoe import <submodule> [as <alias>]' for namespace clarity)"
                )

    for md in MD_FILES:
        rel = md.relative_to(ROOT)
        text = md.read_text(encoding="utf-8")
        for match in _FENCED_PY_RE.finditer(text):
            block_start = text[: match.start()].count("\n") + 1
            for offset, raw_line in enumerate(match.group(1).splitlines(), 1):
                stripped = raw_line.strip()
                if stripped.startswith("from pahoe."):
                    errors.append(
                        f"Bare submodule import in {rel}:{block_start + offset}: '{stripped}' "
                        "(use 'from pahoe import <submodule> [as <alias>]' for namespace clarity)"
                    )
    return len(py_files)


def main() -> int:
    errors: list[str] = []
    svg_texts = check_svg_xml(errors)
    check_roadmap_counts(svg_texts, errors)
    check_array_api_baseline(svg_texts, errors)
    check_relative_links(errors)
    py_count = check_qualified_imports(errors)

    if errors:
        print("check_docs_sync.py FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"check_docs_sync.py OK ({len(SVGS)} SVGs valid, {len(MD_FILES)} markdown files checked, "
        f"{py_count} example/app Python files checked, counts synced)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
