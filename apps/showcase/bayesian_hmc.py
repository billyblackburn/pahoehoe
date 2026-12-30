"""Interactive Bayesian HMC — plain-Python showcase app (no marimo).

Parallel-chain Hamiltonian Monte Carlo using Slang ``[Differentiable]`` /
``bwd_diff()`` via ``pahoe_workloads.mcmc``, with inline SVG posterior plots and a
standalone HTML report (zero matplotlib, zero notebook dependency).

Run:
    python apps/showcase/bayesian_hmc.py                              # headless summary
    python apps/showcase/bayesian_hmc.py --model banana --out hmc.html
    python apps/showcase/bayesian_hmc.py --chains 512 --step-size 0.06 --out report.html
"""

from __future__ import annotations

import argparse
import html
import math
import tempfile
from pathlib import Path

import numpy as np
import pahoe
from pahoe_workloads import mcmc


def _svg_main(m_id: str, res, x_data: np.ndarray, y_data: np.ndarray | None, true_w: float, true_b: float) -> str:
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
        return (
            f'<svg viewBox="0 0 {W} {H}" style="width:100%;max-width:{W}px;height:{H}px;background:#11131a;border-radius:10px;display:block;">'
            + "".join(lines_svg)
            + true_line
            + "".join(pts_svg)
            + f'<text x="14" y="18" fill="#9aa4b2" font-size="11" font-family="sans-serif">{caption}</text>'
            + "</svg>"
        )

    if m_id == "logistic":
        xmin, xmax, ymin, ymax = -2.7, 2.7, -0.08, 1.08

        def sx(v: float) -> float:
            return PAD + (v - xmin) / (xmax - xmin) * (W - 2 * PAD)

        def sy(v: float) -> float:
            return (H - PAD) - (v - ymin) / (ymax - ymin) * (H - 2 * PAD)

        xs_grid = np.linspace(xmin, xmax, 50)
        curves = []
        for idx in sample_idx:
            w_s, b_s = float(flat_draws[idx, 0]), float(flat_draws[idx, 1])
            pts = " ".join(
                f"{sx(float(xg)):.1f},{sy(1.0/(1.0+math.exp(-max(-20.0, min(20.0, w_s*xg+b_s))))):.1f}"
                for xg in xs_grid
            )
            curves.append(f'<polyline fill="none" stroke="#ff7a3d" stroke-opacity="0.18" stroke-width="1.5" points="{pts}"/>')
        pts_svg = [
            f'<circle cx="{sx(float(xv)):.1f}" cy="{sy(float(yv)):.1f}" r="3.2" fill="#38bdf8" fill-opacity="0.85"/>'
            for xv, yv in zip(x_data, y_data)
        ]
        caption = "Orange curves = 70 posterior probability curves P(y=1|x) · Blue dots = observed 0/1 outcomes"
        return (
            f'<svg viewBox="0 0 {W} {H}" style="width:100%;max-width:{W}px;height:{H}px;background:#11131a;border-radius:10px;display:block;">'
            + "".join(curves)
            + "".join(pts_svg)
            + f'<text x="14" y="18" fill="#9aa4b2" font-size="11" font-family="sans-serif">{caption}</text>'
            + "</svg>"
        )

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
    return (
        f'<svg viewBox="0 0 {W} {H}" style="width:100%;max-width:{W}px;height:{H}px;background:#11131a;border-radius:10px;display:block;">'
        + "".join(pts_svg)
        + f'<text x="14" y="18" fill="#9aa4b2" font-size="11" font-family="sans-serif">{caption}</text>'
        + "</svg>"
    )


def _svg_hist(res) -> str:
    flat_draws = res.draws.reshape(-1, res.draws.shape[-1])
    p0_name = res.param_names[0]
    p0_vals = flat_draws[:, 0]
    counts, _edges = np.histogram(p0_vals, bins=28)
    max_c = max(int(counts.max()), 1)
    hw, hh, hpad = 620, 120, 20
    bw = (hw - 2 * hpad) / len(counts)
    bars = []
    for i, c in enumerate(counts):
        bh = (int(c) / max_c) * (hh - 36)
        bx = hpad + i * bw
        by = (hh - 14) - bh
        bars.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(bw-1.5, 1.0):.1f}" height="{bh:.1f}" fill="#38bdf8" rx="2"/>'
        )
    return (
        f'<svg viewBox="0 0 {hw} {hh}" style="width:100%;max-width:{hw}px;height:{hh}px;background:#11131a;border-radius:10px;display:block;">'
        + "".join(bars)
        + f'<text x="14" y="16" fill="#9aa4b2" font-size="11" font-family="sans-serif">'
        f"Posterior distribution of {p0_name}: mean={res.summary[p0_name].mean:.3f}, "
        f"95% CI=[{res.summary[p0_name].p025:.3f}, {res.summary[p0_name].p975:.3f}]</text></svg>"
    )


def run_hmc(args: argparse.Namespace) -> dict:
    dev = pahoe.default_device()
    rng = np.random.default_rng(int(args.seed))
    m_id = args.model
    x_data = rng.uniform(-2.5, 2.5, size=int(args.data_points)).astype(np.float32)

    if m_id == "linear_regression":
        true_w, true_b = 1.8, -0.4
        y_data = (
            true_w * x_data + true_b + rng.normal(0.0, float(args.noise), size=x_data.size)
        ).astype(np.float32)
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
        n_chains=int(args.chains),
        n_warmup=int(args.warmup),
        n_draws=int(args.draws),
        step_size=float(args.step_size),
        n_leapfrog=int(args.leapfrog),
        seed=int(args.seed),
        device=dev,
    )

    max_rhat = max(p.r_hat for p in res.summary.values())
    if res.accept_rate < 0.35:
        verdict_kind = "warn"
        verdict_md = (
            f"**Step size too large!** Acceptance rate dropped to **{res.accept_rate*100:.1f}%** "
            f"(max R-hat = `{max_rhat:.2f}`). The marbles are overshooting the bowl — lower **Step Size (ε)**."
        )
    elif max_rhat > 1.06:
        verdict_kind = "warn"
        verdict_md = (
            f"**Chains still mixing** (max R-hat = `{max_rhat:.2f}`, accept = `{res.accept_rate*100:.1f}%`). "
            "Try increasing **Leapfrog Steps (L)** or nudging **Step Size (ε)**."
        )
    else:
        verdict_kind = "success"
        verdict_md = (
            f"**Converged cleanly!** `{res.n_chains * res.n_draws:,}` posterior draws in **`{res.elapsed_ms:.1f} ms`** "
            f"(`{res.draws_per_sec:,.0f} draws/s`) · Accept = `{res.accept_rate*100:.1f}%` · max R-hat = `{max_rhat:.3f}`"
        )
    return {
        "m_id": m_id,
        "res": res,
        "max_rhat": max_rhat,
        "verdict_kind": verdict_kind,
        "verdict_md": verdict_md,
        "main_svg": _svg_main(m_id, res, x_data, y_data, true_w, true_b),
        "hist_svg": _svg_hist(res),
        "markdown": res.to_markdown(),
    }


def _report_html(report: dict, args: argparse.Namespace, device_name: str) -> str:
    md_lines = []
    for raw in str(report["markdown"]).splitlines():
        if raw.startswith("#"):
            md_lines.append(f"<h3>{html.escape(raw.lstrip('# ').strip())}</h3>")
        elif raw.strip():
            md_lines.append(f"<pre>{html.escape(raw)}</pre>")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>pahoehoe — Bayesian HMC ({html.escape(report['m_id'])} &middot; {html.escape(device_name)})</title>
<style>
  body {{ margin: 0; background: #0b1120; color: #e2e8f0; font-family: system-ui, sans-serif; }}
  main {{ max-width: 720px; margin: 0 auto; padding: 24px 20px 40px; }}
  h1 {{ font-size: 22px; }}
  h2 {{ font-size: 16px; color: #cbd5e1; margin-top: 25px; }}
  .verdict {{ border-radius: 10px; padding: 12px 16px; margin: 14px 0; font-size: 14px; line-height: 1.5; }}
  .verdict.success {{ background: #052e16; border: 1px solid #22c55e; }}
  .verdict.warn {{ background: #422006; border: 1px solid #f59e0b; }}
  pre {{ background: #111827; border: 1px solid #1f2937; border-radius: 8px; padding: 10px 12px;
         font-size: 12px; overflow-x: auto; }}
  code {{ color: #fdba74; }}
  .meta {{ color: #94a3b8; font-size: 13px; }}
</style>
</head>
<body>
<main>
  <h1>pahoehoe — Interactive Bayesian HMC ({html.escape(report['m_id'])})</h1>
  <p class="meta">Device <code>{html.escape(device_name)}</code> &middot; Slang <code>[Differentiable]</code> +
  <code>bwd_diff()</code> parallel-chain Hamiltonian Monte Carlo &middot;
  {int(args.chains)} chains &times; {int(args.draws)} draws, {int(args.leapfrog)} leapfrog steps</p>
  <div class="verdict {report['verdict_kind']}">{html.escape(report['verdict_md'])}</div>
  {report['main_svg']}
  {report['hist_svg']}
  <h2>Summary</h2>
  {''.join(md_lines)}
</main>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pahoehoe — Interactive Bayesian HMC (plain-Python showcase app)")
    parser.add_argument(
        "--model",
        choices=["linear_regression", "logistic", "banana"],
        default="linear_regression",
        help="Bayesian model (default: linear_regression).",
    )
    parser.add_argument("--chains", type=int, default=256, help="Parallel GPU chains (default: 256).")
    parser.add_argument("--data-points", type=int, default=45, help="Data points N (default: 45).")
    parser.add_argument("--noise", type=float, default=0.55, help="Data noise sigma (default: 0.55).")
    parser.add_argument("--step-size", type=float, default=0.04, help="HMC step size epsilon (default: 0.04).")
    parser.add_argument("--leapfrog", type=int, default=12, help="Leapfrog steps L (default: 12).")
    parser.add_argument("--warmup", type=int, default=220, help="Warmup draws per chain (default: 220).")
    parser.add_argument("--draws", type=int, default=160, help="Post-warmup draws per chain (default: 160).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--out", type=Path, default=None, help="Write a standalone HTML report (.html) or main plot (.svg).")
    parser.add_argument("--open", action="store_true", help="Open the HTML report in a browser (writes a temp file if --out is omitted).")
    args = parser.parse_args(argv)
    if args.chains < 1 or args.data_points < 2 or args.leapfrog < 1 or args.draws < 1 or args.warmup < 0:
        parser.error("invalid HMC configuration")

    dev = pahoe.default_device()
    report = run_hmc(args)
    res = report["res"]
    out = args.out
    if out is None and args.open:
        out = Path(tempfile.gettempdir()) / f"pahoe_hmc_{args.model}.html"
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".svg":
            out.write_text(report["main_svg"], encoding="utf-8")
        elif out.suffix.lower() in (".html", ".htm"):
            out.write_text(_report_html(report, args, dev.name), encoding="utf-8")
        else:
            raise SystemExit(f"FAIL: --out must end in .html or .svg, got {out.suffix!r}")
        if args.open and out.suffix.lower() in (".html", ".htm"):
            import webbrowser

            try:
                webbrowser.open(out.resolve().as_uri())
            except Exception:
                pass

    print(
        f"bayesian_hmc.py OK ({report['m_id']}): {res.n_chains * res.n_draws:,} draws in {res.elapsed_ms:.1f}ms "
        f"({res.draws_per_sec:,.0f} draws/s), accept={res.accept_rate*100:.1f}%, max_rhat={report['max_rhat']:.3f}"
        + (f", out={out}" if out is not None else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
