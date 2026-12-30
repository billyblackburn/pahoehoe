"""Native scikit-learn Array API dispatch on pahoe.Array (GPU-resident estimators).

Stepping in for: the NumPy handoff used by ``sklearn_example.py`` for the subset of
scikit-learn estimators and metrics tagged for ``array_api_dispatch=True``. With
``SCIPY_ARRAY_API=1`` set before importing SciPy/scikit-learn and
``sklearn.config_context(array_api_dispatch=True)``, estimators receive
``pahoe.Array`` inputs directly, run their array math through ``pahoe.array_api``
on Vulkan, and return ``pahoe.Array`` outputs. scikit-learn still owns estimator
logic/fitting orchestration; small scalar control-flow values may sync to host.

Requires optional scikit-learn + SciPy:
    pip install scikit-learn scipy
    SCIPY_ARRAY_API=1 python examples/integrations/array_api/sklearn_array_api_example.py

(The script sets ``SCIPY_ARRAY_API=1`` before importing sklearn/scipy, so running
it directly also works; the env var must be set before importing those modules in
your own process.)
"""

from __future__ import annotations

import os

# scikit-learn's array API mode requires SciPy's own array API support to be
# enabled before scipy/sklearn are imported.
os.environ["SCIPY_ARRAY_API"] = "1"

import numpy as np
import pahoe


def main() -> None:
    # Check optional dependencies before opening the GPU device.
    try:
        from sklearn import config_context
        from sklearn.decomposition import PCA
        from sklearn.linear_model import Ridge
        from sklearn.metrics import r2_score
        from sklearn.naive_bayes import GaussianNB
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise SystemExit(
            "sklearn_array_api_example.py requires scikit-learn and SciPy: "
            "pip install scikit-learn scipy"
        ) from exc

    dev = pahoe.default_device()
    rng = np.random.default_rng(7)
    n_train, n_test, n_features = 192, 48, 6
    coef = rng.normal(size=n_features).astype(np.float32)
    X_train = rng.normal(size=(n_train, n_features)).astype(np.float32)
    y_train = (X_train @ coef + 0.05 * rng.normal(size=n_train)).astype(np.float32)
    X_test = rng.normal(size=(n_test, n_features)).astype(np.float32)
    y_test = (X_test @ coef + 0.05 * rng.normal(size=n_test)).astype(np.float32)
    cls_train = (X_train[:, 0] + 0.4 * X_train[:, 1] > 0.0).astype(np.int32)
    cls_test = (X_test[:, 0] + 0.4 * X_test[:, 1] > 0.0).astype(np.int32)

    # CPU baselines for parity checks.
    cpu_scaled_test = StandardScaler().fit(X_train).transform(X_test)
    cpu_ridge = Ridge(alpha=0.1).fit(X_train, y_train)
    cpu_pred = cpu_ridge.predict(X_test)
    cpu_r2 = float(r2_score(y_test, cpu_pred))
    cpu_pca = PCA(n_components=3).fit(X_train)
    cpu_pca_test = cpu_pca.transform(X_test)
    cpu_nb = GaussianNB().fit(X_train, cls_train)
    cpu_labels = cpu_nb.predict(X_test)

    Xtr = pahoe.asarray(X_train, device=dev)
    ytr = pahoe.asarray(y_train, device=dev)
    Xte = pahoe.asarray(X_test, device=dev)
    yte = pahoe.asarray(y_test, device=dev)
    ctr = pahoe.asarray(cls_train, device=dev)

    # All estimators run with Array API dispatch against pahoe.array_api.
    with config_context(array_api_dispatch=True):
        scaler = StandardScaler().fit(Xtr)
        scaled_test = scaler.transform(Xte)
        assert isinstance(scaled_test, pahoe.Array)
        np.testing.assert_allclose(scaled_test.to_numpy(), cpu_scaled_test, rtol=1e-5, atol=1e-5)

        ridge = Ridge(alpha=0.1).fit(Xtr, ytr)
        pred = ridge.predict(Xte)
        assert isinstance(pred, pahoe.Array)
        np.testing.assert_allclose(pred.to_numpy(), cpu_pred, rtol=1e-4, atol=1e-4)
        r2_gpu = float(r2_score(yte, pred))
        assert abs(r2_gpu - cpu_r2) < 1e-4, (r2_gpu, cpu_r2)

        pca = PCA(n_components=3).fit(Xtr)
        projected = pca.transform(Xte)
        assert isinstance(projected, pahoe.Array)
        # PCA component signs follow sklearn's deterministic svd_flip convention.
        np.testing.assert_allclose(projected.to_numpy(), cpu_pca_test, rtol=1e-4, atol=1e-4)

        gnb = GaussianNB().fit(Xtr, ctr)
        labels = gnb.predict(Xte)
        assert isinstance(labels, pahoe.Array)
        assert labels.dtype == pahoe.int32
        np.testing.assert_array_equal(labels.to_numpy(), cpu_labels)
        accuracy = float(np.mean(labels.to_numpy() == cls_test))

    print(
        "sklearn_array_api_example.py OK "
        f"(R^2={r2_gpu:.4f}, PCA={tuple(projected.shape)}, NB_acc={accuracy:.3f}, "
        f"stats={dev.stats()})"
    )


if __name__ == "__main__":
    main()
