"""Optuna integration: hyperparameter search over a GPU-resident Vulkan dataset.

Stepping in for: re-uploading training data or computing NumPy loss inside each Optuna trial.
Optuna keeps ownership of the TPE sampler, study state, and optimization loop; ``pahoe.Array``
keeps the dataset resident on Vulkan so every trial evaluates its loss on GPU with zero dataset
re-uploads.

Requires optional Optuna:
    pip install 'optuna>=4.0'

Run:
    python examples/integrations/numpy/optuna_example.py
"""

from __future__ import annotations

import numpy as np
import pahoe


def main() -> None:
    try:
        import optuna
    except ImportError as exc:
        raise SystemExit("optuna_example.py requires Optuna: pip install 'optuna>=4.0'") from exc

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dev = pahoe.default_device()
    rng = np.random.default_rng(7)

    # Synthetic damped-wave curve fit: y = a * exp(-b * t) * sin(2 * t) + noise.
    true_a, true_b = 2.5, 0.45
    n = 4096
    t_np = np.linspace(0.0, 6.0, n, dtype=np.float32)
    sin_2t_np = np.sin(2.0 * t_np).astype(np.float32)
    y_np = (true_a * np.exp(-true_b * t_np) * sin_2t_np + rng.normal(0.0, 0.05, size=n)).astype(np.float32)

    # Upload dataset ONCE before Optuna starts optimizing.
    t_gpu = pahoe.asarray(t_np, device=dev)
    sin_2t_gpu = pahoe.asarray(sin_2t_np, device=dev)
    y_gpu = pahoe.asarray(y_np, device=dev)

    # Baseline loss at poor initial parameters.
    def eval_loss(a: float, b: float) -> float:
        pred = np.float32(a) * np.exp(-np.float32(b) * t_gpu) * sin_2t_gpu
        diff = pred - y_gpu
        return float(np.mean(diff * diff).to_numpy())

    baseline_loss = eval_loss(0.5, 1.5)

    dev.reset_stats()

    def objective(trial: optuna.Trial) -> float:
        a = trial.suggest_float("a", 0.5, 4.0)
        b = trial.suggest_float("b", 0.05, 1.5)
        return eval_loss(a, b)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    n_trials = 30
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    stats = dev.stats()

    # Zero array uploads inside the trial loop; only scalar MSE readbacks leave Vulkan.
    assert stats.uploads == 0, f"expected zero dataset uploads during optimization, got {stats}"
    assert stats.dispatches >= n_trials, f"expected >= {n_trials} GPU dispatches, got {stats}"
    assert study.best_value < baseline_loss * 0.1, (
        f"expected strong loss reduction: best={study.best_value:.5f} vs baseline={baseline_loss:.5f}"
    )
    assert abs(study.best_params["a"] - true_a) < 0.5, f"best a={study.best_params['a']:.3f} vs {true_a}"
    assert abs(study.best_params["b"] - true_b) < 0.25, f"best b={study.best_params['b']:.3f} vs {true_b}"

    print(
        f"optuna_example.py OK (a={study.best_params['a']:.3f}, b={study.best_params['b']:.3f}, "
        f"loss={study.best_value:.5f}, uploads={stats.uploads}, dispatches={stats.dispatches})"
    )


if __name__ == "__main__":
    main()
