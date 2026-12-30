"""soundfile plugin: WAV I/O with a GPU FFT low-pass filter on pahoe.Array.

Stepping in for: CPU NumPy/SciPy frequency-domain filtering after ``soundfile.read()``.
soundfile/libsndfile owns audio codecs, sample rate, channel layout, and float32 I/O; pahoe
runs rFFT -> frequency-domain mask -> inverse rFFT on Vulkan and hands float32 samples back
for soundfile to write.

Requires optional soundfile:
    pip install soundfile

Run:
    python examples/integrations/numpy/soundfile_example.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pahoe


def main() -> None:
    # Check the optional dependency before allocating any Vulkan resources.
    try:
        import soundfile as sf
    except ImportError as exc:
        raise SystemExit("soundfile_example.py requires soundfile: pip install soundfile") from exc

    dev = pahoe.default_device()
    sample_rate = 16000
    t = np.arange(sample_rate, dtype=np.float32) / np.float32(sample_rate)
    # 440 Hz tone to keep + 6 kHz tone to remove with a 2 kHz low-pass filter.
    signal = (
        0.5 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 6000.0 * t)
    ).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        src_path = Path(td) / "mixed.wav"
        dst_path = Path(td) / "filtered.wav"

        # soundfile encodes and decodes a lossless float32 WAV.
        sf.write(src_path, signal, sample_rate, subtype="FLOAT")
        loaded, fs = sf.read(src_path, dtype="float32")
        assert fs == sample_rate and loaded.shape == signal.shape

        # GPU spectral filter: upload samples, rFFT, mask frequencies <= 2 kHz, inverse rFFT.
        audio_gpu = pahoe.asarray(loaded, device=dev)
        spectrum = pahoe.fft.rfft(audio_gpu)
        freqs = pahoe.fft.rfftfreq(loaded.size, d=1.0 / sample_rate, device=dev)
        mask = pahoe.where(freqs <= 2000.0, 1.0, 0.0)
        filtered_gpu = pahoe.fft.irfft(spectrum * mask, n=loaded.size)
        filtered = filtered_gpu.to_numpy()
        assert filtered.shape == loaded.shape and filtered.dtype == np.float32

        # CPU reference and tone-energy checks: 440 Hz survives, 6 kHz is attenuated.
        ref_spec = np.fft.rfft(loaded)
        ref_freqs = np.fft.rfftfreq(loaded.size, d=1.0 / sample_rate)
        ref = np.fft.irfft(ref_spec * (ref_freqs <= 2000.0), n=loaded.size).astype(np.float32)
        np.testing.assert_allclose(filtered, ref, rtol=1e-4, atol=1e-4)

        def tone_mag(x: np.ndarray, hz: float) -> float:
            spec = np.abs(np.fft.rfft(x))
            return float(spec[int(round(hz * x.size / sample_rate))])

        assert tone_mag(filtered, 440.0) > 0.8 * tone_mag(loaded, 440.0)
        assert tone_mag(filtered, 6000.0) < 0.05 * tone_mag(loaded, 6000.0)

        # soundfile writes the filtered samples and preserves sample rate/subtype metadata.
        sf.write(dst_path, filtered, sample_rate, subtype="FLOAT")
        out, fs_out = sf.read(dst_path, dtype="float32")
        info = sf.info(dst_path)
        assert fs_out == sample_rate and info.samplerate == sample_rate
        assert info.channels == 1 and info.subtype == "FLOAT"
        np.testing.assert_allclose(out, filtered, rtol=0, atol=1e-6)

    print("soundfile_example.py OK")


if __name__ == "__main__":
    main()
