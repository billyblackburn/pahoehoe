"""Zero-dependency terminal formatting helpers (Unicode boxes, ANSI colors, byte units)."""

from __future__ import annotations

import os
import re
import sys
from typing import Optional, Sequence

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def use_color(color: Optional[bool] = None) -> bool:
    """Return whether ANSI color codes should be emitted for stdout."""
    if color is not None:
        return bool(color)
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


def _wrap(code: str, text: str, enabled: bool) -> str:
    if not enabled or not text:
        return text
    return f"\x1b[{code}m{text}\x1b[0m"


def bold(text: str, enabled: bool = True) -> str:
    return _wrap("1", text, enabled)


def dim(text: str, enabled: bool = True) -> str:
    return _wrap("2", text, enabled)


def green(text: str, enabled: bool = True) -> str:
    return _wrap("32", text, enabled)


def red(text: str, enabled: bool = True) -> str:
    return _wrap("31", text, enabled)


def cyan(text: str, enabled: bool = True) -> str:
    return _wrap("36", text, enabled)


def yellow(text: str, enabled: bool = True) -> str:
    return _wrap("33", text, enabled)


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def visible_len(text: str) -> int:
    return len(strip_ansi(text))


def fmt_bytes(n: int) -> str:
    """Format a byte count concisely using binary units."""
    val = float(n)
    sign = "-" if val < 0 else ""
    val = abs(val)
    if val < 1024:
        return f"{sign}{int(val)} B"
    val /= 1024.0
    if val < 1024:
        return f"{sign}{val:.1f} KiB"
    val /= 1024.0
    if val < 1024:
        return f"{sign}{val:.2f} MiB"
    val /= 1024.0
    return f"{sign}{val:.2f} GiB"


def render_box(
    title: str,
    sections: Sequence[tuple[Optional[str], Sequence[tuple[str, str]]]],
    *,
    color: Optional[bool] = None,
) -> str:
    """Render an aligned Unicode box with optional titled sections and ANSI styling."""
    ansi = use_color(color)
    key_width = 0
    for _, rows in sections:
        for k, _ in rows:
            kw = visible_len(k)
            if kw > key_width:
                key_width = kw

    inner_width = visible_len(title) + 2
    for heading, rows in sections:
        if heading:
            hw = visible_len(heading) + 2
            if hw > inner_width:
                inner_width = hw
        for k, v in rows:
            rw = key_width + 3 + visible_len(v) if k else visible_len(v)
            if rw > inner_width:
                inner_width = rw

    def _rule(left: str, right: str, label: Optional[str] = None, *, is_title: bool = False) -> str:
        if not label:
            return dim(f"{left}{'─' * (inner_width + 2)}{right}", ansi)
        lw = visible_len(label)
        fill = max(1, inner_width - lw - 1)
        styled_label = bold(cyan(label, ansi), ansi) if is_title else dim(label, ansi)
        dashes = "─" * fill
        return f"{dim(f'{left}─ ', ansi)}{styled_label}{dim(f' {dashes}{right}', ansi)}"

    lines: list[str] = [_rule("╭", "╮", title, is_title=True)]
    for s_idx, (heading, rows) in enumerate(sections):
        if heading is not None:
            lines.append(_rule("├", "┤", heading))
        elif s_idx > 0:
            lines.append(_rule("├", "┤"))
        for k, v in rows:
            if k:
                pad_k = " " * (key_width - visible_len(k))
                content = f"{dim(k + pad_k, ansi)} {dim(':', ansi)} {v}"
                content_len = key_width + 3 + visible_len(v)
            else:
                content = v
                content_len = visible_len(v)
            pad_r = " " * max(0, inner_width - content_len)
            lines.append(f"{dim('│', ansi)} {content}{pad_r} {dim('│', ansi)}")

    lines.append(_rule("╰", "╯"))
    return "\n".join(lines)


def format_summary(obj: object, *, color: Optional[bool] = None) -> str:
    """Return a formatted Unicode box summary for pahoehoe runtime objects."""
    box_fn = getattr(obj, "box", None)
    if callable(box_fn):
        return str(box_fn(color=color))
    summary_fn = getattr(obj, "summary", None)
    if callable(summary_fn):
        try:
            return str(summary_fn(color=color))
        except TypeError:
            return str(summary_fn())
    describe_fn = getattr(obj, "describe", None)
    if callable(describe_fn):
        return render_box(type(obj).__name__, [(None, [("summary", str(describe_fn()))])], color=color)
    return render_box(type(obj).__name__, [(None, [("repr", repr(obj))])], color=color)


def show(obj: object, *, color: Optional[bool] = None, file: object = None) -> None:
    """Print a pretty Unicode box summary of any pahoehoe object (Array, Kernel, Device, Buffer, etc.)."""
    target = sys.stdout if file is None else file
    use_ansi = color
    if use_ansi is None and target is not sys.stdout:
        if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
            use_ansi = False
        else:
            use_ansi = bool(getattr(target, "isatty", lambda: False)())
    print(format_summary(obj, color=use_ansi), file=target)
