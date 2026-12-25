"""Krita Python plugin: apply pahoehoe Vulkan/Slang filters to the active paint layer.

Stepping in for: hand-written NumPy/GEGL pixel loops or external filter scripts.
Krita owns the document, UI, layers, selection, and Undo stack; this plugin reads
the active paint layer's BGRA pixels through the Krita Node API, runs GPU FFT
convolution / unsharp masking through pahoehoe, and writes the filtered pixels
back to the same layer bounds.

Requires pahoehoe (and its NumPy dependency) importable inside Krita's Python
interpreter. The plugin shows an actionable message instead of failing silently
if either Krita cannot write the layer or pahoehoe is unavailable.
"""

from __future__ import annotations

import numpy as np
from krita import Extension, Krita

try:  # Krita 5.x ships PyQt5.
    from PyQt5.QtCore import QByteArray
    from PyQt5.QtWidgets import QMessageBox
except ImportError:  # Krita 6 / Qt 6 builds.
    from PyQt6.QtCore import QByteArray
    from PyQt6.QtWidgets import QMessageBox

from .filters import apply_filter

_ACTIONS = (
    ("pahoehoe_krita_gaussian_blur", "pahoehoe: Gaussian Blur Layer", "blur"),
    ("pahoehoe_krita_unsharp_mask", "pahoehoe: Unsharp Mask Layer", "sharpen"),
)


class PahoehoeKritaExtension(Extension):
    """Register the pahoehoe filter actions in Krita's Tools > Scripts menu."""

    def __init__(self, parent):
        super().__init__(parent)

    def setup(self):
        pass

    def createActions(self, window):
        for action_id, label, filter_name in _ACTIONS:
            action = window.createAction(action_id, label, "tools/scripts")
            action.triggered.connect(
                lambda checked=False, name=filter_name: self.apply_filter_to_active_layer(name)
            )

    def _warn(self, title: str, text: str, *, critical: bool = False) -> None:
        box = QMessageBox.critical if critical else QMessageBox.warning
        box(None, f"pahoehoe \u2014 {title}", text)

    def apply_filter_to_active_layer(self, filter_name: str) -> bool:
        """Read active paint layer pixels, run a pahoehoe filter, and write them back."""
        app = Krita.instance()
        doc = app.activeDocument()
        if doc is None:
            self._warn("No document", "Open a document and select a paint layer first.")
            return False

        node = doc.activeNode()
        if node is None or node.type() != "paintlayer":
            self._warn(
                "Unsupported layer",
                "Select a paint layer (not a group, mask, vector, file, or clone layer).",
            )
            return False

        if doc.colorModel() != "RGBA" or doc.colorDepth() != "U8":
            self._warn(
                "Unsupported color space",
                "pahoehoe Krita filters currently require an 8-bit RGBA (U8) document.",
            )
            return False

        bounds = node.bounds()
        if not bounds.isValid() or bounds.width() <= 0 or bounds.height() <= 0:
            self._warn("Empty layer", "The active paint layer has no pixels to filter.")
            return False

        x, y = bounds.x(), bounds.y()
        width, height = bounds.width(), bounds.height()
        raw = node.pixelData(x, y, width, height)
        if raw.isEmpty():
            self._warn("Empty layer", "Krita returned no pixel data for the active layer.")
            return False

        pixels = np.frombuffer(bytes(raw), dtype=np.uint8)
        expected = width * height * 4
        if pixels.size < expected:
            self._warn(
                "Pixel layout mismatch",
                f"Expected {expected} BGRA bytes for {width}x{height}, got {pixels.size}.",
            )
            return False
        pixels = pixels[:expected].reshape(height, width, 4).copy()

        try:
            filtered = apply_filter(pixels, filter_name)
        except ImportError as exc:
            self._warn(
                "pahoehoe not available",
                "Install pahoehoe in Krita's Python environment first "
                "(or make it importable on Krita's sys.path).\n\n"
                f"Import error: {exc}",
                critical=True,
            )
            return False
        except Exception as exc:
            self._warn(
                "GPU filter failed",
                f"pahoehoe could not run the '{filter_name}' filter:\n{exc}",
                critical=True,
            )
            return False

        ok = node.setPixelData(QByteArray(filtered.tobytes()), x, y, width, height)
        if not ok:
            self._warn(
                "Layer is not writable",
                "Krita refused to write the filtered pixels back; make sure the active "
                "layer is an unlocked paint layer.",
            )
            return False

        doc.refreshProjection()
        try:
            doc.waitForDone()
            doc.setModified(True)
        except Exception:
            pass
        return True


def register_extension(instance=None) -> PahoehoeKritaExtension:
    """Create and register the extension; also invoked at Krita plugin load time."""
    app = instance or Krita.instance()
    extension = PahoehoeKritaExtension(app)
    app.addExtension(extension)
    return extension


register_extension()

__all__ = ["PahoehoeKritaExtension", "register_extension"]
