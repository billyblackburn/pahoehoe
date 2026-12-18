import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="pahoehoe — Interactive Bayesian HMC (PyMC on Vulkan)")


@app.cell
def _():
    import math

    import marimo as mo
    import numpy as np
    import pahoe
    from pahoe import mcmc

    return math, mcmc, mo, np, pahoe


@app.cell
def _(mo, pahoe):
    dev = pahoe.default_device()
    info = dev.info()
    mo.vstack(
        [
            mo.md(
                f"""
                # pahoehoe — Interactive Bayesian HMC (PyMC-Style Inference on Vulkan)

                **Device:** `{info.name}` (`Vulkan {info.api_version}`, `{info.driver_name}`) ·
                **Engine:** Slang `[Differentiable]` + `bwd_diff()` parallel-chain Hamiltonian Monte Carlo
                """
            ),
            mo.accordion(
                {
                    "Plain-English Guide: What is PyMC / HMC doing? (Click to read)": mo.md(
                        """
                        - **Normal curve fitting** gives you *one* best line — no idea how confident you should be.
                        - **Bayesian inference (PyMC)** gives you a **cloud of plausible lines** (the *posterior*) so you can see your exact uncertainty.
                        - **Hamiltonian Monte Carlo (HMC)** turns probability upside-down into a smooth bowl, drops **hundreds of frictionless marbles (parallel chains)** onto GPU threads, kicks each marble with random momentum, and uses **Slang `bwd_diff()`** for gravity (the exact gradient of log-probability).
                        - **Try this while sliding:**
                          1. Drop **Data Points** to `12` → watch the orange uncertainty fan widen. Slide to `150` → watch it tighten!
                          2. Push **Step Size (ε)** up to `0.25` → watch **Acceptance Rate** crash and **R-hat** rise above `1.05` (the marbles overshoot the bowl — that's why PyMC tunes step size!).
                          3. Switch to **2D Banana** → see how HMC navigates a curved canyon that naive random-walk samplers get stuck in.
                        """
                    )
                }
            ),
        ]
    )
    return (dev,)


@app.cell
def _(mo):
    model_picker = mo.ui.dropdown(
        options={
            "Bayesian Linear Regression (uncertainty fan)": "linear_regression",
            "Bayesian Logistic Classification (sigmoid uncertainty)": "logistic",
            "2D Banana Posterior (classic PyMC geometry test)": "banana",
        },
        value="Bayesian Linear Regression (uncertainty fan)",
        label="Bayesian Model",
    )
    n_chains = mo.ui.slider(64, 1024, value=256, step=64, show_value=True, full_width=True, label="Parallel GPU Chains")
    n_data = mo.ui.slider(10, 150, value=45, step=5, show_value=True, full_width=True, label="Data Points (N)")
    noise_sigma = mo.ui.slider(0.15, 1.5, value=0.55, step=0.05, show_value=True, full_width=True, label="Data Noise (σ)")
    step_size = mo.ui.slider(0.01, 0.25, value=0.04, step=0.005, show_value=True, full_width=True, label="HMC Step Size (ε)")
    n_leapfrog = mo.ui.slider(4, 24, value=12, step=2, show_value=True, full_width=True, label="Leapfrog Steps (L)")

    mo.vstack(
        [
            model_picker,
            mo.hstack([n_chains, n_data], widths="equal", gap=2),
            mo.hstack([noise_sigma, step_size], widths="equal", gap=2),
            n_leapfrog,
        ],
        gap=0.5,
    )
    return model_picker, n_chains, n_data, n_leapfrog, noise_sigma, step_size


@app.cell
def _(dev, math, mcmc, mo, model_picker, n_chains, n_data, n_leapfrog, noise_sigma, np, step_size):
    rng = np.random.default_rng(42)
    m_id = model_picker.value
    x_data = rng.uniform(-2.5, 2.5, size=int(n_data.value)).astype(np.float32)

    if m_id == "linear_regression":
        true_w, true_b = 1.8, -0.4
        y_data = (true_w * x_data + true_b + rng.normal(0.0, float(noise_sigma.value), size=x_data.size)).astype(np.float32)
    elif m_id == "logistic":
        true_w, true_b = 2.2, -0.3
        probs = 1.0 / (1.0 + np.exp(-(true_w * x_data + true_b)))
        y_data = (rng.random(x_data.size) < probs).astype(np.float32)
    else:
        true_w, true_b = 0.0, 0.625
        y_data = None

    res = mcmc.sample_hmc(
        m_id,
        x=x_data if y_data is not None else None,
        y=y_data,
        n_chains=int(n_chains.value),
        n_warmup=220,
        n_draws=160,
        step_size=float(step_size.value),
        n_leapfrog=int(n_leapfrog.value),
        seed=42,
        device=dev,
    )

    # Health verdict in plain English
    max_rhat = max(p.r_hat for p in res.summary.values())
    if res.accept_rate < 0.35:
        verdict = mo.callout(
            mo.md(
                f"**Step size too large!** Acceptance rate dropped to **{res.accept_rate*100:.1f}%** "
                f"(max R-hat = `{max_rhat:.2f}`). The marbles are overshooting the bowl — lower **Step Size (ε)**."
            ),
            kind="warn",
        )
    elif max_rhat > 1.06:
        verdict = mo.callout(
            mo.md(
                f"**Chains still mixing** (max R-hat = `{max_rhat:.2f}`, accept = `{res.accept_rate*100:.1f}%`). "
                f"Try increasing **Leapfrog Steps (L)** or nudging **Step Size (ε)**."
            ),
            kind="warn",
        )
    else:
        verdict = mo.callout(
            mo.md(
                f"**Converged cleanly!** `{res.n_chains * res.n_draws:,}` posterior draws in **`{res.elapsed_ms:.1f} ms`** "
                f"(`{res.draws_per_sec:,.0f} draws/s`) · Accept = `{res.accept_rate*100:.1f}%` · max R-hat = `{max_rhat:.3f}`"
            ),
            kind="success",
        )

    # Inline SVG visual (zero matplotlib, zero virtual-file 404s)
    W, H, PAD = 620, 260, 32
    flat_draws = res.draws.reshape(-1, res.draws.shape[-1])
    sample_idx = np.linspace(0, len(flat_draws) - 1, min(70, len(flat_draws)), dtype=int)

    if m_id == "linear_regression":
        xmin, xmax = -2.7, 2.7
        ymin = min(float(y_data.min()) - 1.0, -5.5)
        ymax = max(float(y_data.max()) + 1.0, 5.5)

        def sx(v: float) -> float:
            return PAD + (v - xmin) / (xmax - xmin) * (W - 2 * PAD)

        def sy(v: float) -> float:
            return (H - PAD) - (v - ymin) / (ymax - ymin) * (H - 2 * PAD)

        lines_svg = []
        for idx in sample_idx:
            w_s, b_s = float(flat_draws[idx, 0]), float(flat_draws[idx, 1])
            lines_svg.append(
                f'<line x1="{sx(xmin):.1f}" y1="{sy(w_s*xmin+b_s):.1f}" '
                f'x2="{sx(xmax):.1f}" y2="{sy(w_s*xmax+b_s):.1f}" '
                f'stroke="#ff7a3d" stroke-opacity="0.18" stroke-width="1.5"/>'
            )
        true_line = (
            f'<line x1="{sx(xmin):.1f}" y1="{sy(true_w*xmin+true_b):.1f}" '
            f'x2="{sx(xmax):.1f}" y2="{sy(true_w*xmax+true_b):.1f}" '
            f'stroke="#4ade80" stroke-dasharray="6 4" stroke-width="2.2"/>'
        )
        pts_svg = [
            f'<circle cx="{sx(float(xv)):.1f}" cy="{sy(float(yv)):.1f}" r="3.2" fill="#e2e8f0" fill-opacity="0.88"/>'
            for xv, yv in zip(x_data, y_data)
        ]
        caption = "Orange fan = 70 posterior regression lines (uncertainty) · Green dashed = true line · White dots = data"
        main_svg = (
            f'<svg viewBox="0 0 {W} {H}" style="width:100%;max-width:{W}px;height:{H}px;background:#11131a;border-radius:10px;display:block;">'
            + "".join(lines_svg)
            + true_line
            + "".join(pts_svg)
            + f'<text x="14" y="18" fill="#9aa4b2" font-size="11" font-family="sans-serif">{caption}</text>'
            + "</svg>"
        )

    elif m_id == "logistic":
        xmin, xmax, ymin, ymax = -2.7, 2.7, -0.08, 1.08

        def sx(v: float) -> float:
            return PAD + (v - xmin) / (xmax - xmin) * (W - 2 * PAD)

        def sy(v: float) -> float:
            return (H - PAD) - (v - ymin) / (ymax - ymin) * (H - 2 * PAD)

        xs_grid = np.linspace(xmin, xmax, 50)
        curves = []
        for idx in sample_idx:
            w_s, b_s = float(flat_draws[idx, 0]), float(flat_draws[idx, 1])
            pts = " ".join(f"{sx(float(xg)):.1f},{sy(1.0/(1.0+math.exp(-max(-20.0, min(20.0, w_s*xg+b_s))))):.1f}" for xg in xs_grid)
            curves.append(f'<polyline fill="none" stroke="#ff7a3d" stroke-opacity="0.18" stroke-width="1.5" points="{pts}"/>')
        pts_svg = [
            f'<circle cx="{sx(float(xv)):.1f}" cy="{sy(float(yv)):.1f}" r="3.2" fill="#38bdf8" fill-opacity="0.85"/>'
            for xv, yv in zip(x_data, y_data)
        ]
        caption = "Orange curves = 70 posterior probability curves P(y=1|x) · Blue dots = observed 0/1 outcomes"
        main_svg = (
            f'<svg viewBox="0 0 {W} {H}" style="width:100%;max-width:{W}px;height:{H}px;background:#11131a;border-radius:10px;display:block;">'
            + "".join(curves)
            + "".join(pts_svg)
            + f'<text x="14" y="18" fill="#9aa4b2" font-size="11" font-family="sans-serif">{caption}</text>'
            + "</svg>"
        )

    else:
        # 2D Banana scatter of 1,500 GPU posterior samples
        sub = flat_draws[np.linspace(0, len(flat_draws) - 1, min(1500, len(flat_draws)), dtype=int)]
        xmin, xmax, ymin, ymax = -4.5, 4.5, -1.5, 7.5

        def sx(v: float) -> float:
            return PAD + (v - xmin) / (xmax - xmin) * (W - 2 * PAD)

        def sy(v: float) -> float:
            return (H - PAD) - (v - ymin) / (ymax - ymin) * (H - 2 * PAD)

        pts_svg = [
            f'<circle cx="{sx(float(p[0])):.1f}" cy="{sy(float(p[1])):.1f}" r="2.0" fill="#ff7a3d" fill-opacity="0.45"/>'
            for p in sub
            if xmin <= p[0] <= xmax and ymin <= p[1] <= ymax
        ]
        caption = "1,500 GPU HMC draws tracing the curved 2D Banana (Rosenbrock) posterior"
        main_svg = (
            f'<svg viewBox="0 0 {W} {H}" style="width:100%;max-width:{W}px;height:{H}px;background:#11131a;border-radius:10px;display:block;">'
            + "".join(pts_svg)
            + f'<text x="14" y="18" fill="#9aa4b2" font-size="11" font-family="sans-serif">{caption}</text>'
            + "</svg>"
        )

    # Inline SVG posterior histogram for the primary parameter
    p0_name = res.param_names[0]
    p0_vals = flat_draws[:, 0]
    counts, edges = np.histogram(p0_vals, bins=28)
    max_c = max(int(counts.max()), 1)
    hw, hh, hpad = 620, 120, 20
    bw = (hw - 2 * hpad) / len(counts)
    bars = []
    for i, c in enumerate(counts):
        bh = (int(c) / max_c) * (hh - 36)
        bx = hpad + i * bw
        by = (hh - 14) - bh
        bars.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(bw-1.5, 1.0):.1f}" height="{bh:.1f}" fill="#38bdf8" rx="2"/>')
    hist_svg = (
        f'<svg viewBox="0 0 {hw} {hh}" style="width:100%;max-width:{hw}px;height:{hh}px;background:#11131a;border-radius:10px;display:block;">'
        + "".join(bars)
        + f'<text x="14" y="16" fill="#9aa4b2" font-size="11" font-family="sans-serif">'
        f'Posterior distribution of {p0_name}: mean={res.summary[p0_name].mean:.3f}, '
        f'95% CI=[{res.summary[p0_name].p025:.3f}, {res.summary[p0_name].p975:.3f}]</text></svg>'
    )

    if not mo.running_in_notebook():
        print(
            f"bayesian_hmc.py OK ({m_id}): {res.n_chains*res.n_draws:,} draws in {res.elapsed_ms:.1f}ms "
            f"({res.draws_per_sec:,.0f} draws/s), accept={res.accept_rate*100:.1f}%, max_rhat={max_rhat:.3f}"
        )
        print("Launch interactive app: pixi run app-hmc  (or: marimo run apps/bayesian_hmc.py)")

    mo.vstack(
        [
            verdict,
            mo.Html(main_svg),
            mo.Html(hist_svg),
            mo.md(res.to_markdown()),
        ],
        gap=0.75,
    )
    return


if __name__ == "__main__":
    app.run()
