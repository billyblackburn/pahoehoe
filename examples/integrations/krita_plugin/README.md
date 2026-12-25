# Krita plugin — GPU filters for paint layers

**Stepping in for:** CPU/GEGL pixel-filter loops on the active paint layer (here Gaussian blur
and unsharp mask). Krita keeps ownership of the document, UI, layers, selection, and Undo
behavior; `pahoehoe` runs the FFT convolution and unsharp masking on Vulkan/Slang.

Requires Krita (Python plugin support) with `pahoehoe` and its NumPy dependency importable
from Krita's Python interpreter.

## Install

1. Locate Krita's resources folder: **Settings > Manage Resources… > Open Resources Folder**.
2. Create/enter its `pykrita` subfolder (e.g. `~/.local/share/krita/pykrita/`).
3. Copy `pahoehoe_krita/` and `pahoehoe_krita.desktop` into `pykrita/`.
4. Restart Krita, open **Settings > Configure Krita > Python Plugin Manager**, enable
   **pahoehoe GPU filters**, and restart once more.
5. Open a document and select an unlocked **paint layer**; use **Tools > Scripts >
   pahoehoe: Gaussian Blur Layer** or **pahoehoe: Unsharp Mask Layer**.

The active document must be 8-bit RGBA (`RGBA` / `U8`) — the standard Krita default. The
plugin reads `Node.pixelData` as packed BGRA bytes, preserves the alpha channel, and writes
the result back with `Node.setPixelData`.

## Notes

- If Krita uses a bundled Python (AppImage/Flatpak/Windows builds), make sure `pahoehoe` is
  importable in that interpreter (not only in the system Python). On Linux, `libvulkan1` and
  a working Vulkan driver must be visible inside Krita's runtime; Flatpak builds need the
  Vulkan device permission exposed to the app.
- Filters operate on RGB and preserve the original alpha channel, so layer transparency and
  selection geometry stay unchanged.
- For a zero-copy in-canvas Vulkan texture pipeline, see the separate app-level bridge plan;
  this plugin deliberately uses Krita's stable host-buffer API first.

## Headless verification

The filter core (`pahoehoe_krita/filters.py`) has no Krita/Qt imports and can be tested with
NumPy + pahoehoe directly:

```bash
PYTHONPATH=examples/integrations/krita_plugin:python pixi run python - <<'PY'
import numpy as np
from pahoehoe_krita.filters import gaussian_blur_bgra, unsharp_mask_bgra

pixels = np.zeros((32, 32, 4), dtype=np.uint8)
pixels[..., 3] = 255
pixels[14:18, 14:18, 1] = 255  # green square in BGRA
blurred = gaussian_blur_bgra(pixels, sigma=1.5)
sharpened = unsharp_mask_bgra(blurred, sigma=1.0, amount=0.8)
assert blurred.shape == pixels.shape and sharpened.shape == pixels.shape
np.testing.assert_array_equal(blurred[..., 3], pixels[..., 3])
print("krita filters OK")
PY
```
