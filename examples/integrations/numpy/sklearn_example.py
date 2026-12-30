"""Native scikit-learn on CPU with GPU feature preparation via one NumPy handoff.

Stepping in for: the CPU NumPy preprocessing step (windowed FFT magnitudes + log1p
compression) that normally feeds a scikit-learn estimator. pahoehoe runs feature preparation
on Vulkan and makes one explicit ``.to_numpy()`` handoff; scikit-learn owns the estimator
(``StandardScaler`` + ``Ridge``) on CPU. This works with every scikit-learn estimator, not
just the subset tagged for ``array_api_dispatch=True``, and needs no ``SCIPY_ARRAY_API`` flag.

Requires optional scikit-learn:
    pip install scikit-learn

Run:
    python examples/integrations/numpy/sklearn_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def main() -> None:
    # Check the optional dependency before allocating a Vulkan device.
    try:
        from sklearn.linear_model import Ridge
        from sklearn.metrics import r2_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise SystemExit("sklearn_example.py requires scikit-learn: pip install scikit-learn") from exc

    dev = pahoe.default_device()
    rng = np.random.default_rng(0)
    n_train, n_test, seq_len = 192, 48, 128

    # Deterministic synthetic sensor waveforms: three tones (5, 13, 21 cycles/window) with
    # random amplitudes/phases plus noise. The regression target is a linear function of
    # those amplitudes, so spectral features are informative for the downstream estimator.
    t = np.arange(seq_len, dtype=np.float32) / seq_len
    freqs = np.array([5.0, 13.0, 21.0], dtype=np.float32)

    def synth(n: int) -> tuple[np.ndarray, np.ndarray]:
        amps = rng.uniform(0.5, 2.0, size=(n, 3)).astype(np.float32)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=(n, 3)).astype(np.float32)
        noise = rng.normal(0.0, 0.1, size=(n, seq_len)).astype(np.float32)
        waves = (
            amps[:, 0:1] * np.sin(2.0 * np.pi * freqs[0] * t)[None, :]
            + amps[:, 1:2] * np.sin(2.0 * np.pi * freqs[1] * t + phases[:, 1:2])
            + amps[:, 2:3] * np.cos(2.0 * np.pi * freqs[2] * t)
            + noise
        )
        y = (
            2.0 * amps[:, 0] - 1.2 * amps[:, 1] + 0.8 * amps[:, 2] + 0.05 * noise[:, 0]
        ).astype(np.float32)
        return waves.astype(np.float32), y

    waves_train, y_train = synth(n_train)
    waves_test, y_test = synth(n_test)

    # GPU feature preparation: standard NumPy FFT/log1p calls dispatch through pahoe.Array
    # to Slang kernels. Only the final feature matrices cross back to host NumPy.
    def gpu_spectral_features(waves: np.ndarray) -> np.ndarray:
        x_gpu = pahoe.asarray(waves, device=dev)  # (n_samples, seq_len) float32 on Vulkan
        spectrum = np.fft.rfft(x_gpu, axis=1)  # (n_samples, seq_len // 2 + 1) complex64
        return np.log1p(np.abs(spectrum)).to_numpy()  # explicit GPU -> CPU handoff

    features_train = gpu_spectral_features(waves_train)
    features_test = gpu_spectral_features(waves_test)
    assert features_train.shape == (n_train, seq_len // 2 + 1)
    assert features_train.dtype == np.float32

    # Scikit-learn pipeline runs unchanged on CPU: every estimator works with this handoff,
    # with no array_api_dispatch / SCIPY_ARRAY_API configuration.
    model = make_pipeline(StandardScaler(), Ridge(alpha=0.1))
    model.fit(features_train, y_train)
    predictions = model.predict(features_test)
    r2 = float(r2_score(y_test, predictions))
    assert r2 > 0.90, f"Expected strong Ridge fit from spectral features, got R^2={r2:.3f}"
    print(f"sklearn_example.py OK (train={n_train}, test={n_test}, R^2={r2:.3f})")


if __name__ == "__main__":
    main()
