import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="pahoehoe — Mini-Llama Vulkan Trainer")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import pahoe
    from pahoe.mini_llama import BUILTIN_CORPORA, CharTokenizer, MiniLlama, MiniLlamaConfig

    ckpt_dir = Path.home() / ".cache" / "pahoehoe" / "checkpoints"
    return BUILTIN_CORPORA, CharTokenizer, MiniLlama, MiniLlamaConfig, ckpt_dir, mo, pahoe


@app.cell
def _(mo, pahoe):
    dev = pahoe.default_device()
    info = dev.info()
    mo.md(
        f"""
        # pahoehoe — Zero-PyTorch Mini-Llama on Vulkan

        **Device:** `{info.name}` (`Vulkan {info.api_version}`, `{info.driver_name}`) ·
        **Architecture:** RMSNorm + RoPE + Causal Attention + `[Differentiable]` SwiGLU + GPU AdamW ·
        **GGUF:** zero-dep llama GGUF load/save with packed Q4_0/Q8_0/F16 fused Slang inference
        """
    )
    return (dev,)


@app.cell
def _(BUILTIN_CORPORA, ckpt_dir, mo):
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
    save_btn = mo.ui.run_button(label="Save .npz Checkpoint")
    load_btn = mo.ui.run_button(label="Load .npz Checkpoint")

    gguf_path = mo.ui.text(
        value=str(ckpt_dir / "mini_llama.gguf"),
        placeholder="/path/to/llama.gguf",
        full_width=True,
        label="GGUF checkpoint path (llama architecture; pass tokenizer= for production text models)",
    )
    dequantize_on_load = mo.ui.checkbox(
        value=False,
        label="Dequantize GGUF on load (dense float32 — enables training and checkpoint saving)",
    )
    load_gguf_btn = mo.ui.run_button(label="Load GGUF")
    save_gguf_btn = mo.ui.run_button(label="Save GGUF (Q4_0/Q8_0/F16)")
    dequant_btn = mo.ui.run_button(label="Dequantize Packed Weights")

    gguf_controls = mo.vstack(
        [
            gguf_path,
            dequantize_on_load,
            mo.hstack([load_gguf_btn, save_gguf_btn, dequant_btn], gap=1),
        ],
        gap=0.5,
    )
    mo.vstack(
        [
            mo.hstack([corpus_picker, model_preset], widths="equal", gap=2),
            mo.hstack([steps_slider, lr_slider], widths="equal", gap=2),
            mo.hstack([train_btn, reset_btn, save_btn, load_btn], gap=1),
            mo.accordion({"GGUF checkpoints (llama.cpp format, zero extra packages)": gguf_controls}),
        ],
        gap=0.75,
    )
    return (
        corpus_picker,
        dequant_btn,
        dequantize_on_load,
        gguf_path,
        load_btn,
        load_gguf_btn,
        lr_slider,
        model_preset,
        reset_btn,
        save_btn,
        save_gguf_btn,
        steps_slider,
        train_btn,
    )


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
    # Persistent model state across Train / Continue / Reset / GGUF clicks
    get_state, set_state = mo.state({"model": None, "key": None, "last_stats": None, "msg": "Ready to train."})
    return get_state, set_state


@app.cell
def _(
    BUILTIN_CORPORA,
    CharTokenizer,
    MiniLlama,
    MiniLlamaConfig,
    ckpt_dir,
    corpus_picker,
    custom_text,
    dequant_btn,
    dequantize_on_load,
    dev,
    get_state,
    gguf_path,
    load_btn,
    load_gguf_btn,
    lr_slider,
    mo,
    model_preset,
    pahoe,
    reset_btn,
    save_btn,
    save_gguf_btn,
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

    ckpt_path = ckpt_dir / "mini_llama.npz"
    gguf_cache_path = ckpt_dir / "mini_llama.gguf"
    state = dict(get_state())
    model = state.get("model")
    key = state.get("key")
    last_stats = state.get("last_stats")
    msg = state.get("msg", "Ready to train.")
    cfg_key = (corpus_picker.value, model_preset.value, len(text_source))
    changed = False

    def _new_model() -> MiniLlama:
        tok = CharTokenizer.from_text(text_source)
        if model_preset.value == "balanced":
            cfg = MiniLlamaConfig(vocab_size=tok.vocab_size, d_model=96, n_heads=4, n_layers=2, d_ff=256, seq_len=64)
        else:
            cfg = MiniLlamaConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4, n_layers=1, d_ff=160, seq_len=48)
        return MiniLlama(cfg, tok, seed=42, device=dev)

    def _packed_count(m: MiniLlama) -> int:
        return sum(isinstance(param, pahoe.GGUFWeight) for param in m.params.values())

    def _mixed_gguf_types(m: MiniLlama) -> dict[str, str]:
        cfg = m.config
        # Q4_0/Q8_0 pack 32 values per block; require inner dims divisible by 32.
        if cfg.d_model % 32 != 0 or cfg.d_ff % 32 != 0:
            return {}
        types = {"token_embd.weight": "Q8_0", "output.weight": "Q8_0"}
        for i in range(cfg.n_layers):
            pfx = f"blk.{i}"
            types.update(
                {
                    f"{pfx}.attn_q.weight": "Q4_0",
                    f"{pfx}.attn_k.weight": "Q4_0",
                    f"{pfx}.attn_v.weight": "Q8_0",
                    f"{pfx}.attn_output.weight": "Q4_0",
                    f"{pfx}.ffn_gate.weight": "F16",
                    f"{pfx}.ffn_up.weight": "Q8_0",
                    f"{pfx}.ffn_down.weight": "Q4_0",
                }
            )
        return types

    if load_gguf_btn.value:
        changed = True
        raw_path = gguf_path.value.strip()
        if not raw_path:
            msg = "Enter a GGUF checkpoint path before clicking Load GGUF."
        else:
            try:
                model = MiniLlama.from_gguf(
                    raw_path,
                    device=dev,
                    dequantize=bool(dequantize_on_load.value),
                )
                key = cfg_key
                last_stats = None
                packed = _packed_count(model)
                if packed:
                    msg = (
                        f"Loaded GGUF `{raw_path}` ({model.num_parameters:,} params, {packed} packed "
                        f"quantized matrices, vocab={model.tokenizer.vocab_size}) — inference-only; "
                        "use Dequantize Packed Weights to enable training."
                    )
                else:
                    msg = (
                        f"Loaded GGUF `{raw_path}` as dense float32 ({model.num_parameters:,} params, "
                        f"vocab={model.tokenizer.vocab_size}) — training/checkpointing enabled."
                    )
            except (OSError, RuntimeError, ValueError, KeyError, NotImplementedError) as exc:
                msg = f"GGUF load failed: {exc}"
    elif load_btn.value:
        changed = True
        if ckpt_path.exists():
            try:
                model = MiniLlama.load_checkpoint(ckpt_path, device=dev)
                key = cfg_key
                last_stats = None
                msg = f"Loaded checkpoint `{ckpt_path}` ({model.step_num} steps)."
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                msg = f"Checkpoint load failed: {exc}"
        else:
            msg = f"No checkpoint found at {ckpt_path}."
    elif model is None or reset_btn.value or key != cfg_key:
        changed = True
        model = _new_model()
        key = cfg_key
        last_stats = None
        msg = "Initialized fresh weights."

    if dequant_btn.value:
        changed = True
        packed_before = _packed_count(model)
        if packed_before:
            model.dequantize()
            msg = (
                f"Dequantized {packed_before} packed GGUF matrices to dense float32 — "
                "training and checkpoint saving enabled."
            )
        else:
            msg = "Model already has dense float32 weights; nothing to dequantize."

    if save_gguf_btn.value:
        changed = True
        try:
            tensor_types = _mixed_gguf_types(model)
            out_path = model.save_gguf(gguf_cache_path, tensor_types=tensor_types)
            mode = "mixed Q4_0/Q8_0/F16" if tensor_types else "F32"
            msg = (
                f"Saved {mode} GGUF to `{out_path}` ({out_path.stat().st_size:,} bytes). "
                "Click Load GGUF to reload it with packed fused Slang inference."
            )
        except (RuntimeError, TypeError, ValueError) as exc:
            msg = f"GGUF save skipped: {exc}"

    if train_btn.value:
        changed = True
        try:
            res = model.train(
                text_source,
                steps=int(steps_slider.value),
                batch_size=12,
                lr=float(lr_slider.value),
                seed=42,
            )
            last_stats = res
            msg = (
                f"Trained +{steps_slider.value} steps (total {model.step_num}) in {res.elapsed_s:.2f}s "
                f"({res.tokens_per_sec:,.0f} tok/s) — loss {res.losses[0]:.3f} -> {res.final_loss:.3f}"
            )
        except (RuntimeError, ValueError) as exc:
            msg = f"Training skipped: {exc}"

    if save_btn.value:
        changed = True
        try:
            model.save_checkpoint(ckpt_path)
            msg = f"Saved checkpoint to `{ckpt_path}` ({model.step_num} steps)."
        except RuntimeError as exc:
            msg = f"Checkpoint save skipped: {exc}"

    if changed:
        set_state({"model": model, "key": key, "last_stats": last_stats, "msg": msg})

    # Render inline SVG loss curve (zero matplotlib, zero virtual-file 404s)
    hist = model.loss_history
    packed_now = _packed_count(model)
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
    elif packed_now:
        chart_view = mo.callout(
            mo.md(
                f"**{model.num_parameters:,} params** (`vocab={model.tokenizer.vocab_size}`) with "
                f"**{packed_now} packed quantized matrices** — generation uses fused Slang "
                "dequant+matmul; click **Dequantize Packed Weights** to enable training/checkpointing."
            ),
            kind="info",
        )
    else:
        chart_view = mo.callout(
            mo.md(f"**{model.num_parameters:,} params** (`vocab={model.tokenizer.vocab_size}`). Click **Train / Continue on GPU** to start!"),
            kind="info",
        )

    mo.vstack([mo.md(f"**Status:** {msg}"), chart_view], gap=0.5)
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
    if not mo.running_in_notebook():
        print(f"Mini-Llama ({model.num_parameters:,} params, step={model.step_num}) | sample:\n{generated}")
        print("\nLaunch interactive app: pixi run app-llama  (or: marimo run apps/mini_llama.py)")
    mo.callout(mo.md(f"```text\n{generated}\n```"), kind="neutral")
    return


if __name__ == "__main__":
    app.run()
