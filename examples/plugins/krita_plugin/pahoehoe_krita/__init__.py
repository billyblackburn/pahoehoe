"""pahoehoe Krita plugin package.

Krita imports this package to register the Tools > Scripts filter actions. The pure
filter helpers in ``filters.py`` can also be imported headlessly (without Krita/Qt)
for testing outside Krita.
"""

from __future__ import annotations

try:
    import krita as _krita  # noqa: F401
except ImportError:
    # Outside Krita (e.g. headless filter tests), expose only the pure helpers.
    __all__ = []
else:
    from .plugin import PahoehoeKritaExtension, register_extension

    __all__ = ["PahoehoeKritaExtension", "register_extension"]
