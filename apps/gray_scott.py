import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="pahoehoe — 60 FPS GPU Gray-Scott Reaction-Diffusion")


@app.cell
def _():
    import struct
    import threading
    import time

    import marimo as mo
    import numpy as np
    import pahoe
    from _stream import encode_rgba_jpeg, start_mjpeg_server, stream_html

    return (
        encode_rgba_jpeg,
        mo,
        np,
        pahoe,
        start_mjpeg_server,
        stream_html,
        struct,
        threading,
        time,
    )


@app.cell
def _(encode_rgba_jpeg, np, pahoe, start_mjpeg_server, struct, threading, time):
    PRESETS = {
        "Mitosis": {
            "feed": 0.0367,
            "kill": 0.0649,
            "Du": 0.16,
            "Dv": 0.08,
            "note": "dividing cell blobs (f=0.0367, k=0.0649)",
        },
        "Coral": {
            "feed": 0.0545,
            "kill": 0.0620,
            "Du": 0.16,
            "Dv": 0.08,
            "note": "branching coral growth (f=0.0545, k=0.0620)",
        },
        "Maze / Fingerprints": {
            "feed": 0.0290,
            "kill": 0.0570,
            "Du": 0.16,
            "Dv": 0.08,
            "note": "labyrinth stripes and fingerprint ridges (f=0.0290, k=0.0570)",
        },
        "Solitons": {
            "feed": 0.0300,
            "kill": 0.0620,
            "Du": 0.16,
            "Dv": 0.08,
            "note": "localized self-trapped spots (f=0.0300, k=0.0620)",
        },
        "Chaos": {
            "feed": 0.0260,
            "kill": 0.0510,
            "Du": 0.16,
            "Dv": 0.08,
            "note": "turbulent waves and breaking fronts (f=0.0260, k=0.0510)",
        },
    }
    COLORMAPS = {
        "Magma": 1,
        "Viridis": 0,
        "Inferno": 2,
        "Glacier": 3,
        "Ember": 4,
    }

    device = pahoe.default_device()
    info = device.info()
    step_kern = device.cached_kernel(
        "domains/gray_scott.slang",
        entry="gray_scott_step",
        num_buffers=2,
        push_bytes=24,
    )

    _COLORMAP_SLANG = """
    [[vk::binding(0, 0)]] StructuredBuffer<float2> state;
    [[vk::binding(1, 0)]] RWStructuredBuffer<uint> rgba_out;

    struct CmapPC {
        uint width;
        uint height;
        uint mode;
        float gain;
    };
    [[vk::push_constant]] ConstantBuffer<CmapPC> pc;

    float3 ramp5(float t, float3 c0, float3 c1, float3 c2, float3 c3, float3 c4) {
        float x = saturate(t) * 4.0f;
        if (x < 1.0f) return lerp(c0, c1, x);
        if (x < 2.0f) return lerp(c1, c2, x - 1.0f);
        if (x < 3.0f) return lerp(c2, c3, x - 2.0f);
        return lerp(c3, c4, x - 3.0f);
    }

    float3 map_color(float t, uint mode) {
        if (mode == 0u) {
            return ramp5(t, float3(0.267f, 0.005f, 0.329f), float3(0.229f, 0.322f, 0.545f),
                            float3(0.128f, 0.567f, 0.551f), float3(0.369f, 0.788f, 0.382f),
                            float3(0.993f, 0.906f, 0.144f));
        }
        if (mode == 1u) {
            return ramp5(t, float3(0.001f, 0.000f, 0.014f), float3(0.316f, 0.071f, 0.485f),
                            float3(0.716f, 0.215f, 0.475f), float3(0.987f, 0.535f, 0.382f),
                            float3(0.987f, 0.991f, 0.749f));
        }
        if (mode == 2u) {
            return ramp5(t, float3(0.001f, 0.000f, 0.014f), float3(0.345f, 0.062f, 0.430f),
                            float3(0.735f, 0.216f, 0.330f), float3(0.978f, 0.557f, 0.035f),
                            float3(0.988f, 1.000f, 0.644f));
        }
        if (mode == 3u) {
            return ramp5(t, float3(0.004f, 0.016f, 0.090f), float3(0.016f, 0.153f, 0.402f),
                            float3(0.036f, 0.443f, 0.690f), float3(0.278f, 0.769f, 0.851f),
                            float3(0.953f, 0.996f, 1.000f));
        }
        return ramp5(t, float3(0.000f, 0.000f, 0.000f), float3(0.270f, 0.030f, 0.020f),
                        float3(0.650f, 0.160f, 0.020f), float3(0.960f, 0.500f, 0.060f),
                        float3(1.000f, 0.930f, 0.620f));
    }

    [shader("compute")]
    [numthreads(16, 16, 1)]
    void colormap_pass(uint3 tid : SV_DispatchThreadID) {
        uint x = tid.x;
        uint y = tid.y;
        if (x >= pc.width || y >= pc.height) return;
        uint i = y * pc.width + x;
        float ndv = saturate(pow(max(state[i].y * pc.gain, 0.0f), 0.78f));
        float3 c = map_color(ndv, pc.mode);
        uint r8 = uint(saturate(c.x) * 255.0f + 0.5f);
        uint g8 = uint(saturate(c.y) * 255.0f + 0.5f);
        uint b8 = uint(saturate(c.z) * 255.0f + 0.5f);
        rgba_out[i] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
    }
    """
    cmap_kern = pahoe.compile_kernel(_COLORMAP_SLANG, entry="colormap_pass", device=device)

    engine = {
        "lock": threading.Lock(),
        "playing": True,
        "target_fps": 60,
        "size": 512,
        "buf_size": 0,
        "buf_a": None,
        "buf_b": None,
        "rgba_buf": None,
        "seed_mode": "drops",
        "seed": 42,
        "reset_needed": True,
        "feed": 0.0367,
        "kill": 0.0649,
        "Du": 0.16,
        "Dv": 0.08,
        "substeps": 8,
        "colormap": 1,
        "step": 0,
        "fps_ema": 60.0,
        "gpu_ms": 0.0,
    }

    def _make_seed(size: int, mode: str, seed: int) -> np.ndarray:
        uv = np.empty((size, size, 2), dtype=np.float32)
        uv[..., 0] = 1.0
        uv[..., 1] = 0.0
        yy, xx = np.mgrid[0:size, 0:size]

        def splat(region) -> None:
            uv[region, 0] = 0.5
            uv[region, 1] = 0.25

        if mode == "drops":
            rng = np.random.default_rng(seed)
            n_drops = max(12, size // 24)
            for _ in range(n_drops):
                cx = rng.uniform(0.07, 0.93) * size
                cy = rng.uniform(0.07, 0.93) * size
                rad = rng.uniform(0.009, 0.030) * size
                splat((xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad)
        elif mode == "ring":
            cx = cy = (size - 1) * 0.5
            r2 = (xx - cx) ** 2 + (yy - cy) ** 2
            r_in = 0.24 * size
            r_out = 0.34 * size
            splat((r2 >= r_in * r_in) & (r2 <= r_out * r_out))
        else:
            x0, x1 = int(size * 0.42), int(size * 0.58)
            y0, y1 = int(size * 0.42), int(size * 0.58)
            mask = np.zeros((size, size), dtype=bool)
            mask[y0:y1, x0:x1] = True
            splat(mask)
        return uv

    def render_one_frame() -> bytes:
        with engine["lock"]:
            size = int(engine["size"])
            if engine["buf_a"] is None or engine["buf_size"] != size:
                engine["buf_a"] = device.buffer((size, size, 2), np.float32)
                engine["buf_b"] = device.buffer((size, size, 2), np.float32)
                engine["rgba_buf"] = device.buffer((size, size), np.uint32)
                engine["buf_size"] = size
                engine["reset_needed"] = True

            if engine["reset_needed"]:
                uv = _make_seed(size, engine["seed_mode"], int(engine["seed"]))
                engine["buf_a"].upload(uv)
                engine["buf_b"].upload(uv)
                engine["step"] = 0
                engine["reset_needed"] = False

            a, b = engine["buf_a"], engine["buf_b"]
            grid = ((size + 15) // 16, (size + 15) // 16, 1)
            k_steps = int(engine["substeps"]) if engine["playing"] else 0
            pc_step = struct.pack(
                "<IIffff",
                size,
                size,
                float(engine["Du"]),
                float(engine["Dv"]),
                float(engine["feed"]),
                float(engine["kill"]),
            )
            t0 = time.perf_counter()
            for _ in range(k_steps):
                step_kern.dispatch([a, b], grid, push=pc_step)
                a, b = b, a
            if k_steps:
                engine["buf_a"], engine["buf_b"] = a, b
                engine["step"] += k_steps

            cmap_kern.dispatch(
                [a, engine["rgba_buf"]],
                grid,
                push=struct.pack("<IIIf", size, size, int(engine["colormap"]), 2.4),
            )
            rgba = engine["rgba_buf"].to_numpy().view(np.uint8).reshape(size, size, 4)
            engine["gpu_ms"] = (time.perf_counter() - t0) * 1000.0
            fps_val = engine["fps_ema"]
            step_val = engine["step"]
            gpu_ms = engine["gpu_ms"]

        status = f"{fps_val:.1f} FPS" if engine["playing"] else "PAUSED"
        hud = f"{status}  |  {size}x{size}  |  step={step_val:,}  |  GPU {gpu_ms:.2f} ms"
        return encode_rgba_jpeg(rgba, hud=hud)

    stream_port = start_mjpeg_server(render_one_frame, engine)
    return COLORMAPS, PRESETS, engine, info, render_one_frame, stream_port


@app.cell
def _(info, mo):
    mo.md(
        f"""
        # pahoehoe — 60 FPS Live GPU Gray-Scott Reaction-Diffusion

        Pure Slang 9-point periodic Laplacian ping-pong + GPU colormap pass streaming live from
        **`{info.name}`** (`{info.driver_name}`) — zero extra dependencies. Drag `f`, `k`, `Du`,
        and `Dv` to cross sharp phase boundaries in real time; presets just jump the sliders to
        classic coral / mitosis / maze / soliton / chaos regimes without resetting the field.

        **How the controls shape the picture:**
        - **Feed `f` / Kill `k`** select the reaction regime on the Gray-Scott phase map; small moves morph spots, dividing cells, coral branches, mazes, and chaos. Presets jump to known `(f, k)` points while leaving your current field evolving.
        - **Diffusion `Du` / `Dv`** set how far the two chemicals spread; lower values give finer, sharper structures while higher values spread material and coarsen features. `V` is the autocatalyst shown in the colormap (defaults keep `Dv < Du`).
        - **Substeps / frame** sets simulation speed (higher = faster pattern growth); **Grid** trades resolution/detail for GPU cost; **Colormap** changes only the visualization of `V` concentration, not the dynamics.
        - **Seed buttons** place fresh `V` nuclei: **Random Drops** = many scattered growth centers, **Ring** = circular expanding front, **Center Block** = one compact square seed, **Reset** = default random-drop seed.
        """
    )
    return


@app.cell
def _(COLORMAPS, PRESETS, mo):
    play_toggle = mo.ui.switch(value=True, label="Play / Pause")
    target_fps = mo.ui.dropdown(
        options={"60 FPS": 60, "30 FPS": 30, "15 FPS": 15},
        value="60 FPS",
        label="Target FPS",
    )
    preset = mo.ui.dropdown(
        options=list(PRESETS.keys()),
        value="Mitosis",
        label="Preset",
    )
    resolution = mo.ui.dropdown(
        options={"384x384": 384, "512x512": 512, "768x768": 768, "1024x1024": 1024},
        value="512x512",
        label="Grid",
    )
    colormap = mo.ui.dropdown(
        options=COLORMAPS,
        value="Magma",
        label="Colormap",
    )
    substeps = mo.ui.slider(
        1, 32, step=1, value=8, show_value=True, full_width=True, label="Substeps / frame"
    )
    btn_drops = mo.ui.run_button(label="Random Drops")
    btn_ring = mo.ui.run_button(label="Ring")
    btn_block = mo.ui.run_button(label="Center Block")
    btn_reset = mo.ui.run_button(label="Reset", kind="warn")
    return (
        btn_block,
        btn_drops,
        btn_reset,
        btn_ring,
        colormap,
        play_toggle,
        preset,
        resolution,
        substeps,
        target_fps,
    )


@app.cell
def _(PRESETS, mo, preset):
    # Preset selection recreates these sliders with that regime's (f, k, Du, Dv) defaults.
    _p = PRESETS[preset.value]
    feed = mo.ui.slider(
        0.010, 0.080, step=0.001, value=_p["feed"], show_value=True, full_width=True, label="Feed rate (f)"
    )
    kill = mo.ui.slider(
        0.040, 0.075, step=0.001, value=_p["kill"], show_value=True, full_width=True, label="Kill rate (k)"
    )
    d_u = mo.ui.slider(
        0.05, 0.30, step=0.01, value=_p["Du"], show_value=True, full_width=True, label="Diffusion Du"
    )
    d_v = mo.ui.slider(
        0.02, 0.15, step=0.01, value=_p["Dv"], show_value=True, full_width=True, label="Diffusion Dv"
    )
    preset_note = mo.md(f"**{preset.value}:** {_p['note']}")
    return d_u, d_v, feed, kill, preset_note


@app.cell
def _(
    btn_block,
    btn_drops,
    btn_reset,
    btn_ring,
    colormap,
    d_u,
    d_v,
    engine,
    feed,
    kill,
    play_toggle,
    resolution,
    substeps,
    target_fps,
):
    # Push controls into the live 60 FPS render loop without restarting the stream.
    with engine["lock"]:
        _size = int(resolution.value)
        if _size != int(engine["size"]):
            engine["size"] = _size
            engine["reset_needed"] = True
        if btn_drops.value:
            engine["seed_mode"] = "drops"
            engine["seed"] = int(engine["seed"]) + 1
            engine["reset_needed"] = True
        elif btn_ring.value:
            engine["seed_mode"] = "ring"
            engine["reset_needed"] = True
        elif btn_block.value:
            engine["seed_mode"] = "center"
            engine["reset_needed"] = True
        elif btn_reset.value:
            engine["seed_mode"] = "drops"
            engine["seed"] = 42
            engine["reset_needed"] = True
        engine["playing"] = bool(play_toggle.value)
        engine["target_fps"] = int(target_fps.value)
        engine["feed"] = float(feed.value)
        engine["kill"] = float(kill.value)
        engine["Du"] = float(d_u.value)
        engine["Dv"] = float(d_v.value)
        engine["substeps"] = int(substeps.value)
        engine["colormap"] = int(colormap.value)
    return


@app.cell
def _(
    btn_block,
    btn_drops,
    btn_reset,
    btn_ring,
    colormap,
    d_u,
    d_v,
    engine,
    feed,
    kill,
    mo,
    play_toggle,
    preset,
    preset_note,
    render_one_frame,
    resolution,
    stream_html,
    stream_port,
    substeps,
    target_fps,
):
    if not mo.running_in_notebook():
        _jpg = render_one_frame()
        print(
            f"[gray_scott] size={engine['size']} feed={engine['feed']} kill={engine['kill']} "
            f"step={engine['step']} gpu={engine['gpu_ms']:.2f} ms jpeg={len(_jpg)} bytes"
        )
        print("Launch interactive app: pixi run app-gray-scott  (or: marimo run apps/gray_scott.py)")

    stream_view = mo.Html(stream_html(stream_port, 512, 512))
    controls = mo.vstack(
        [
            mo.hstack([play_toggle, target_fps], justify="start", align="center", gap=1.0),
            preset,
            preset_note,
            feed,
            kill,
            d_u,
            d_v,
            substeps,
            colormap,
            resolution,
            mo.hstack([btn_drops, btn_ring], justify="start", align="center", gap=0.75),
            mo.hstack([btn_block, btn_reset], justify="start", align="center", gap=0.75),
        ],
        gap=0.5,
    )
    mo.hstack([stream_view, controls], align="start", gap=1.5)
    return


if __name__ == "__main__":
    app.run()
