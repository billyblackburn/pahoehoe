import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="pahoehoe — Mini-Llama Vulkan Trainer")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import pahoe
    from pahoe.mini_llama import BUILTIN_CORPORA, CharTokenizer, MiniLlama, MiniLlamaConfig

    return BUILTIN_CORPORA, CharTokenizer, MiniLlama, MiniLlamaConfig, Path, mo, pahoe


@app.cell
def _(mo, pahoe):
    dev = pahoe.default_device()
    info = dev.info()
    mo.md(
        f"""
        # pahoehoe — Zero-PyTorch Mini-Llama on Vulkan

        **Device:** `{info.name}` (`Vulkan {info.api_version}`, `{info.driver_name}`) ·
        **Architecture:** RMSNorm + RoPE + Causal Attention + `[Differentiable]` SwiGLU + GPU AdamW
        """
    )
    return (dev,)


@app.cell
def _(BUILTIN_CORPORA, mo):
    corpus_picker = mo.ui.dropdown(
        options=list(BUILTIN_CORPORA.keys()) + ["Custom Text"],
        value="Shakespeare Sonnets",
        label="Training Corpus",
    )
    model_preset = mo.ui.dropdown(
        options={
            "Fast (~70K params, 1 layer, D=64)": "fast",
            "Balanced (~240K params, 2 layers, D=96)": "balanced",
        },
        value="Fast (~70K params, 1 layer, D=64)",
        label="Model Size",
    )
    steps_slider = mo.ui.slider(20, 400, value=120, step=20, show_value=True, full_width=True, label="Train Steps")
    lr_slider = mo.ui.slider(0.001, 0.01, value=0.005, step=0.0005, show_value=True, full_width=True, label="Peak LR")
    train_btn = mo.ui.run_button(label="Train / Continue on GPU")
    reset_btn = mo.ui.run_button(label="Reset Weights", kind="warn")
    save_btn = mo.ui.run_button(label="Save Checkpoint")
    load_btn = mo.ui.run_button(label="Load Checkpoint")

    mo.vstack(
        [
            mo.hstack([corpus_picker, model_preset], widths="equal", gap=2),
            mo.hstack([steps_slider, lr_slider], widths="equal", gap=2),
            mo.hstack([train_btn, reset_btn, save_btn, load_btn], gap=1),
        ],
        gap=0.75,
    )
    return corpus_picker, load_btn, lr_slider, model_preset, reset_btn, save_btn, steps_slider, train_btn


@app.cell
def _(BUILTIN_CORPORA, corpus_picker, mo):
    custom_text = mo.ui.text_area(
        value=BUILTIN_CORPORA["Volcano & Vulkan Lore"][:1200],
        rows=5,
        full_width=True,
        label="Custom Training Text (used when 'Custom Text' is selected)",
    )
    mo.accordion({"Custom Training Text": custom_text}) if corpus_picker.value != "Custom Text" else custom_text
    return (custom_text,)


@app.cell
def _(mo):
    # Persistent model state across Train / Continue / Reset clicks
    get_state, set_state = mo.state({"model": None, "key": None, "last_stats": None, "msg": "Ready to train."})
    return get_state, set_state


@app.cell
def _(
    BUILTIN_CORPORA,
    CharTokenizer,
    MiniLlama,
    MiniLlamaConfig,
    Path,
    corpus_picker,
    custom_text,
    dev,
    get_state,
    load_btn,
    lr_slider,
    mo,
    model_preset,
    reset_btn,
    save_btn,
    set_state,
    steps_slider,
    train_btn,
):
    text_source = (
        custom_text.value if corpus_picker.value == "Custom Text" else BUILTIN_CORPORA[corpus_picker.value]
    )
    # Repeat short custom texts so batches always have plenty of windows
    if len(text_source) < 512:
        text_source = (text_source + "\n") * (512 // max(len(text_source), 1) + 2)

    ckpt_path = Path.home() / ".cache" / "pahoehoe" / "checkpoints" / "mini_llama.npz"
    state = dict(get_state())
    cfg_key = (corpus_picker.value, model_preset.value, len(text_source))

    def _new_model() -> MiniLlama:
        tok = CharTokenizer.from_text(text_source)
        if model_preset.value == "balanced":
            cfg = MiniLlamaConfig(vocab_size=tok.vocab_size, d_model=96, n_heads=4, n_layers=2, d_ff=256, seq_len=64)
        else:
            cfg = MiniLlamaConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4, n_layers=1, d_ff=160, seq_len=48)
        return MiniLlama(cfg, tok, seed=42, device=dev)

    if state["model"] is None or state["key"] != cfg_key or reset_btn.value:
        model = _new_model()
        state = {"model": model, "key": cfg_key, "last_stats": None, "msg": "Initialized fresh weights."}
        set_state(state)
    else:
        model = state["model"]

    if load_btn.value:
        if ckpt_path.exists():
            model = MiniLlama.load_checkpoint(ckpt_path, device=dev)
            state = {"model": model, "key": cfg_key, "last_stats": None, "msg": f"Loaded checkpoint ({model.step_num} steps)."}
            set_state(state)
        else:
            state["msg"] = f"No checkpoint found at {ckpt_path}."
            set_state(state)

    if train_btn.value:
        res = model.train(text_source, steps=int(steps_slider.value), batch_size=12, lr=float(lr_slider.value), seed=42)
        state["last_stats"] = res
        state["msg"] = (
            f"Trained +{steps_slider.value} steps (total {model.step_num}) in {res.elapsed_s:.2f}s "
            f"({res.tokens_per_sec:,.0f} tok/s) — loss {res.losses[0]:.3f} -> {res.final_loss:.3f}"
        )
        set_state(state)

    if save_btn.value:
        model.save_checkpoint(ckpt_path)
        state["msg"] = f"Saved checkpoint to `{ckpt_path}` ({model.step_num} steps)."
        set_state(state)

    # Render inline SVG loss curve (zero matplotlib, zero virtual-file 404s)
    hist = model.loss_history
    if len(hist) >= 2:
        w, h, pad = 640, 150, 18
        lo_y, hi_y = min(hist), max(hist)
        span_y = max(hi_y - lo_y, 1e-4)
        pts = []
        for idx, val in enumerate(hist):
            px = pad + (idx / (len(hist) - 1)) * (w - 2 * pad)
            py = (h - pad) - ((val - lo_y) / span_y) * (h - 2 * pad)
            pts.append(f"{px:.1f},{py:.1f}")
        svg = (
            f'<svg viewBox="0 0 {w} {h}" style="width:100%;max-width:640px;height:150px;'
            f'background:#11131a;border-radius:8px;display:block;">'
            f'<polyline fill="none" stroke="#ff7a3d" stroke-width="2.2" points="{" ".join(pts)}" />'
            f'<text x="12" y="16" fill="#9aa4b2" font-size="11" font-family="monospace">'
            f'Loss: start {hist[0]:.3f} -> now {hist[-1]:.3f} (step {model.step_num})</text>'
            f"</svg>"
        )
        chart_view = mo.Html(svg)
    else:
        chart_view = mo.callout(
            mo.md(f"**{model.num_parameters:,} params** (`vocab={model.tokenizer.vocab_size}`). Click **Train / Continue on GPU** to start!"),
            kind="info",
        )

    mo.vstack([mo.md(f"**Status:** {state['msg']}"), chart_view], gap=0.5)
    return (model,)


@app.cell
def _(mo):
    prompt_box = mo.ui.text(value="Shall I compare ", full_width=True, label="Prompt")
    max_tokens = mo.ui.slider(30, 240, value=140, step=10, show_value=True, full_width=True, label="Max New Tokens")
    temperature = mo.ui.slider(0.1, 1.5, value=0.7, step=0.05, show_value=True, full_width=True, label="Temperature")
    top_k = mo.ui.slider(1, 40, value=15, step=1, show_value=True, full_width=True, label="Top-K")
    gen_seed = mo.ui.slider(1, 100, value=7, step=1, show_value=True, full_width=True, label="Sampling Seed")

    mo.vstack(
        [
            mo.md("## Live Generation on Vulkan"),
            prompt_box,
            mo.hstack([max_tokens, temperature], widths="equal", gap=2),
            mo.hstack([top_k, gen_seed], widths="equal", gap=2),
        ],
        gap=0.5,
    )
    return gen_seed, max_tokens, prompt_box, temperature, top_k


@app.cell
def _(gen_seed, max_tokens, mo, model, prompt_box, temperature, top_k):
    generated = model.generate(
        prompt_box.value,
        max_new_tokens=int(max_tokens.value),
        temperature=float(temperature.value),
        top_k=int(top_k.value),
        seed=int(gen_seed.value),
    )
    mo.callout(mo.md(f"```text\n{generated}\n```"), kind="neutral")
    if not mo.running_in_notebook():
        print(f"Mini-Llama ({model.num_parameters:,} params, step={model.step_num}) | sample:\n{generated}")
        print("\nLaunch interactive app: pixi run app-llama  (or: marimo run apps/mini_llama.py)")
    return


if __name__ == "__main__":
    app.run()
