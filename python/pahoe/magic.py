"""IPython/Jupyter ``%%slang`` cell magic for in-process Slang compilation & reflection.

Load in a notebook with::

    %load_ext pahoe.magic

Then write Slang directly in a cell::

    %%slang my_kernel --entry compute_main
    [[vk::binding(0, 0)]] RWStructuredBuffer<float> out_buf;
    ...

The magic compiles the cell in-process via ``libslang-compiler.so``, reflects
buffers and push-constant fields, loads the Vulkan pipeline, and injects
``my_kernel`` into the notebook namespace ready for keyword dispatch.
"""

from __future__ import annotations

import shlex
from typing import Optional

from .runtime import Device

_DEFAULT_DEVICE: Optional[Device] = None


def _get_default_device() -> Device:
    global _DEFAULT_DEVICE
    if _DEFAULT_DEVICE is None or not _DEFAULT_DEVICE._ptr:
        _DEFAULT_DEVICE = Device(0)
    return _DEFAULT_DEVICE


def _parse_line(line: str) -> tuple[str, str, Optional[str]]:
    tokens = shlex.split(line)
    if not tokens:
        raise ValueError("Usage: %%slang <var_name> [--entry <entry_name>] [--device <dev_var>]")
    var_name = tokens[0]
    entry = "main"
    dev_var: Optional[str] = None
    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("--entry", "-e") and i + 1 < len(tokens):
            entry = tokens[i + 1]
            i += 2
        elif tok in ("--device", "-d") and i + 1 < len(tokens):
            dev_var = tokens[i + 1]
            i += 2
        else:
            raise ValueError(f"Unknown %%slang option: {tok!r}")
    return var_name, entry, dev_var


def slang_cell_magic(line: str, cell: str, user_ns: dict):
    """Core implementation of ``%%slang`` (also callable directly from tests)."""
    var_name, entry, dev_var = _parse_line(line)
    if dev_var is not None:
        if dev_var not in user_ns:
            raise NameError(f"Device variable {dev_var!r} not found in notebook namespace")
        dev = user_ns[dev_var]
    else:
        dev = _get_default_device()

    kern = dev.load_slang_source(cell, entry=entry, module_name=var_name)
    user_ns[var_name] = kern

    refl = kern.reflection
    rc = kern.runtime_compile_info
    buf_desc = ", ".join(
        f"{b.name}@b{b.binding}({'rw' if b.writable else 'ro'})" for b in (refl.buffers if refl else ())
    )
    pc_desc = ", ".join(
        f"{f.name}:{f.dtype}" + (f"[{f.count}]" if f.count > 1 else "")
        for f in (refl.push_fields if refl else ())
    )
    ms = rc.compile_ms if rc else 0.0
    tg = refl.threadgroup if refl else (1, 1, 1)
    print(
        f"[pahoe %%slang] {var_name} (entry={entry}) compiled in {ms:.1f} ms | "
        f"tg={tg} | buffers=[{buf_desc}] | push({kern.push_bytes}B)=[{pc_desc}]"
    )
    return kern


def load_ipython_extension(ipython) -> None:
    """Register the ``%%slang`` cell magic with IPython/Jupyter."""
    from IPython.core.magic import register_cell_magic

    @register_cell_magic
    def slang(line: str, cell: str):
        return slang_cell_magic(line, cell, ipython.user_ns)
