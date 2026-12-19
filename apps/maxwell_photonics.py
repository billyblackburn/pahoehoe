import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="pahoehoe — Live Maxwell FDTD Inverse Silicon Photonics")


@app.cell
def _():
    import math
    import struct
    import threading
    import time

    import marimo as mo
    import numpy as np
    import pahoe
    from _stream import encode_rgba_jpeg, start_mjpeg_server, stream_html

    return (
        encode_rgba_jpeg,
        math,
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
def _(
    encode_rgba_jpeg,
    math,
    np,
    pahoe,
    start_mjpeg_server,
    struct,
    threading,
    time,
):
    SIM_W = 40
    SIM_H = 40
    PAD = 6
    STEPS = 48
    WIN_START = 34
    WIN_LEN = STEPS - WIN_START + 1
    DT = 0.5
    SIGMA2 = 4.0
    SRC_X = 9
    SRC_Y = 20
    N_CELLS = SIM_W * SIM_H
    GRID_2D = ((SIM_W + 15) // 16, (SIM_H + 15) // 16, 1)
    GRID_1D = ((N_CELLS + 255) // 256, 1, 1)
    BETA_SPLIT = 40.0

    XP_A = 14
    XP_B = 26
    YP_A = 10
    YP_B = 30

    device = pahoe.default_device()
    info = device.info()

    k_h = device.cached_kernel(
        "domains/maxwell_fdtd_fwd.slang", entry="fdtd_h_fwd", num_buffers=6, push_bytes=32
    )
    k_e = device.cached_kernel(
        "domains/maxwell_fdtd_fwd.slang", entry="fdtd_e_fwd", num_buffers=6, push_bytes=32
    )
    k_eb = device.cached_kernel(
        "domains/maxwell_fdtd_bwd.slang", entry="fdtd_e_bwd", num_buffers=8, push_bytes=32
    )
    k_hb = device.cached_kernel(
        "domains/maxwell_fdtd_bwd.slang", entry="fdtd_h_bwd", num_buffers=8, push_bytes=32
    )
    k_ia = device.cached_kernel(
        "domains/maxwell_fdtd_loss.slang", entry="fdtd_intensity_grad_add", num_buffers=4, push_bytes=16
    )
    k_mg = device.cached_kernel(
        "domains/maxwell_fdtd_loss.slang", entry="fdtd_mask_grad", num_buffers=4, push_bytes=16
    )
    k_ce = device.cached_kernel(
        "domains/maxwell_fdtd_loss.slang", entry="fdtd_clamp_eps", num_buffers=4, push_bytes=16
    )
    k_z = device.cached_kernel(
        "domains/maxwell_fdtd_loss.slang", entry="fdtd_zero_two", num_buffers=4, push_bytes=16
    )
    k_adam = device.cached_kernel(
        "autodiff/neural_field_adam.slang", entry="adam_step", num_buffers=4, push_bytes=16
    )

    zero_grid = np.zeros((SIM_H, SIM_W), dtype=np.float32)
    design_mask = np.zeros((SIM_H, SIM_W), dtype=np.float32)
    design_mask[YP_A:YP_B, XP_A:XP_B] = 1.0
    port_top = np.zeros((SIM_H, SIM_W), dtype=np.float32)
    port_top[12:16, 29:32] = 1.0
    port_bottom = np.zeros((SIM_H, SIM_W), dtype=np.float32)
    port_bottom[24:28, 29:32] = 1.0

    ez_hist = [device.from_numpy(zero_grid) for _ in range(STEPS + 1)]
    hx_hist = [device.from_numpy(zero_grid) for _ in range(STEPS + 1)]
    hy_hist = [device.from_numpy(zero_grid) for _ in range(STEPS + 1)]
    b_eps = device.from_numpy(zero_grid)
    b_dmask = device.from_numpy(design_mask)
    b_pmask = device.from_numpy(zero_grid)
    g_ez = device.buffer((SIM_H, SIM_W), np.float32)
    g_hx = device.buffer((SIM_H, SIM_W), np.float32)
    g_hy = device.buffer((SIM_H, SIM_W), np.float32)
    g_ez2 = device.buffer((SIM_H, SIM_W), np.float32)
    g_hx2 = device.buffer((SIM_H, SIM_W), np.float32)
    g_hy2 = device.buffer((SIM_H, SIM_W), np.float32)
    g_eps = device.buffer((SIM_H, SIM_W), np.float32)
    b_adam_m = device.from_numpy(zero_grid)
    b_adam_v = device.from_numpy(zero_grid)
    b_grad_view = device.from_numpy(zero_grid)
    render_fwd_buf = device.buffer((480, 480), np.uint32)
    render_inv_buf = device.buffer((320, 640), np.uint32)

    fwd_ez0 = device.from_numpy(zero_grid)
    fwd_hx0 = device.from_numpy(zero_grid)
    fwd_hy0 = device.from_numpy(zero_grid)
    fwd_ez1 = device.from_numpy(zero_grid)
    fwd_hx1 = device.from_numpy(zero_grid)
    fwd_hy1 = device.from_numpy(zero_grid)
    fwd_bufs = [fwd_ez0, fwd_hx0, fwd_hy0, fwd_ez1, fwd_hx1, fwd_hy1]

    RHO_INIT = 0.45
    _rho_init = np.zeros((SIM_H, SIM_W), dtype=np.float32)
    _rho_init[YP_A:YP_B, XP_A:XP_B] = RHO_INIT

    def _build_eps(rho: np.ndarray, eps_hi: float) -> np.ndarray:
        eps = np.ones((SIM_H, SIM_W), dtype=np.float32)
        eps[18:22, 6:14] = eps_hi
        eps[12:16, 26:34] = eps_hi
        eps[24:28, 26:34] = eps_hi
        eps[YP_A:YP_B, XP_A:XP_B] = 1.0 + rho[YP_A:YP_B, XP_A:XP_B] * (eps_hi - 1.0)
        return eps

    _MAXWELL_RENDER_SLANG = """
    [[vk::binding(0, 0)]] StructuredBuffer<float> ez_in;
    [[vk::binding(1, 0)]] StructuredBuffer<float> eps_in;
    [[vk::binding(2, 0)]] StructuredBuffer<float> grad_in;
    [[vk::binding(3, 0)]] RWStructuredBuffer<uint> rgba_out;

    struct MxRenderPC {
        uint out_w;
        uint out_h;
        uint sim_w;
        uint sim_h;
        uint mode;        // 0 = forward single view, 1 = inverse split view
        uint field_view;  // 0 = |Ez|^2 intensity, 1 = signed Ez
        uint aux_view;    // 0 = permittivity eps, 1 = gradient dL/deps
        float eps_hi;
        float wave_scale;
        float aux_scale;
    };
    [[vk::push_constant]] ConstantBuffer<MxRenderPC> pc;

    float sample_ez(float u, float v) {
        uint W = pc.sim_w;
        uint H = pc.sim_h;
        float x = clamp(u, 0.0f, float(W - 1u));
        float y = clamp(v, 0.0f, float(H - 1u));
        uint x0 = uint(floor(x));
        uint y0 = uint(floor(y));
        uint x1 = min(x0 + 1u, W - 1u);
        uint y1 = min(y0 + 1u, H - 1u);
        float fx = x - float(x0);
        float fy = y - float(y0);
        float a = ez_in[y0 * W + x0];
        float b = ez_in[y0 * W + x1];
        float c = ez_in[y1 * W + x0];
        float d = ez_in[y1 * W + x1];
        return lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
    }

    float sample_eps(float u, float v) {
        uint W = pc.sim_w;
        uint H = pc.sim_h;
        float x = clamp(u, 0.0f, float(W - 1u));
        float y = clamp(v, 0.0f, float(H - 1u));
        uint x0 = uint(floor(x));
        uint y0 = uint(floor(y));
        uint x1 = min(x0 + 1u, W - 1u);
        uint y1 = min(y0 + 1u, H - 1u);
        float fx = x - float(x0);
        float fy = y - float(y0);
        float a = eps_in[y0 * W + x0];
        float b = eps_in[y0 * W + x1];
        float c = eps_in[y1 * W + x0];
        float d = eps_in[y1 * W + x1];
        return lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
    }

    float sample_grad(float u, float v) {
        uint W = pc.sim_w;
        uint H = pc.sim_h;
        float x = clamp(u, 0.0f, float(W - 1u));
        float y = clamp(v, 0.0f, float(H - 1u));
        uint x0 = uint(floor(x));
        uint y0 = uint(floor(y));
        uint x1 = min(x0 + 1u, W - 1u);
        uint y1 = min(y0 + 1u, H - 1u);
        float fx = x - float(x0);
        float fy = y - float(y0);
        float a = grad_in[y0 * W + x0];
        float b = grad_in[y0 * W + x1];
        float c = grad_in[y1 * W + x0];
        float d = grad_in[y1 * W + x1];
        return lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
    }

    float3 mix5(float t, float3 c0, float3 c1, float3 c2, float3 c3, float3 c4) {
        float x = saturate(t) * 4.0f;
        if (x < 1.0f) return lerp(c0, c1, x);
        if (x < 2.0f) return lerp(c1, c2, x - 1.0f);
        if (x < 3.0f) return lerp(c2, c3, x - 2.0f);
        return lerp(c3, c4, x - 3.0f);
    }

    float3 lut_field(float t) {
        float x = saturate(t) * 5.0f;
        float3 c0 = float3(0.00f, 0.00f, 0.03f);
        float3 c1 = float3(0.18f, 0.05f, 0.36f);
        float3 c2 = float3(0.55f, 0.12f, 0.55f);
        float3 c3 = float3(0.90f, 0.35f, 0.45f);
        float3 c4 = float3(1.00f, 0.80f, 0.38f);
        float3 c5 = float3(1.00f, 0.99f, 0.78f);
        if (x < 1.0f) return lerp(c0, c1, x);
        if (x < 2.0f) return lerp(c1, c2, x - 1.0f);
        if (x < 3.0f) return lerp(c2, c3, x - 2.0f);
        if (x < 4.0f) return lerp(c3, c4, x - 3.0f);
        return lerp(c4, c5, x - 4.0f);
    }

    float3 lut_signed(float t) {
        return mix5(
            t,
            float3(2.5f, 9.5f, 39.0f) / 100.0f,
            float3(12.0f, 38.0f, 88.0f) / 100.0f,
            float3(2.0f, 4.0f, 9.0f) / 100.0f,
            float3(94.0f, 42.0f, 10.0f) / 100.0f,
            float3(100.0f, 93.0f, 58.0f) / 100.0f
        );
    }

    float3 lut_eps(float t) {
        float x = saturate(t) * 3.0f;
        float3 c0 = float3(0.02f, 0.03f, 0.08f);
        float3 c1 = float3(6.0f, 9.0f, 16.0f) / 100.0f;
        float3 c2 = float3(0.38f, 0.48f, 0.60f);
        float3 c3 = float3(0.78f, 0.90f, 1.00f);
        if (x < 1.0f) return lerp(c0, c1, x);
        if (x < 2.0f) return lerp(c1, c2, x - 1.0f);
        return lerp(c2, c3, min(x - 2.0f, 1.0f));
    }

    [shader("compute")]
    [numthreads(16, 16, 1)]
    void render_main(uint3 tid : SV_DispatchThreadID) {
        uint x = tid.x;
        uint y = tid.y;
        if (x >= pc.out_w || y >= pc.out_h) return;

        uint panel_w = (pc.mode == 1u) ? (pc.out_w / 2u) : pc.out_w;
        bool is_aux = (pc.mode == 1u) && (x >= panel_w);
        uint lx = is_aux ? (x - panel_w) : x;
        uint ly = y;

        float u = (float(lx) + 0.5f) * float(pc.sim_w) / float(panel_w) - 0.5f;
        float v = (float(ly) + 0.5f) * float(pc.sim_h) / float(pc.out_h) - 0.5f;
        float rho = saturate((sample_eps(u, v) - 1.0f) / max(pc.eps_hi - 1.0f, 1e-6f));

        float3 col;
        if (is_aux) {
            if (pc.aux_view == 1u) {
                float g = sample_grad(u, v);
                float n = tanh(clamp(g / max(pc.aux_scale, 1e-9f), -8.0f, 8.0f));
                col = lut_signed(saturate(n * 0.5f + 0.5f));
            } else {
                col = lut_eps(rho);
            }
        } else {
            float e = sample_ez(u, v);
            if (pc.field_view == 1u) {
                float n = clamp(e / max(pc.wave_scale, 1e-9f), -1.0f, 1.0f);
                col = lut_signed(saturate(n * 0.5f + 0.5f));
            } else {
                float n = sqrt(saturate((e * e) / max(pc.wave_scale, 1e-9f)));
                col = lut_field(n);
            }
            col = lerp(col, float3(0.24f, 0.72f, 0.95f), 0.20f * rho);
        }

        float px_f = float(lx);
        float py_f = float(ly);
        float rx0 = (14.0f / 40.0f) * float(panel_w);
        float rx1 = (26.0f / 40.0f) * float(panel_w);
        float ry0 = (10.0f / 40.0f) * float(pc.out_h);
        float ry1 = (30.0f / 40.0f) * float(pc.out_h);
        if (px_f >= rx0 && px_f <= rx1 && py_f >= ry0 && py_f <= ry1) {
            float d = min(min(px_f - rx0, rx1 - px_f), min(py_f - ry0, ry1 - py_f));
            if (d <= 1.5f) col = lerp(col, float3(0.80f, 0.88f, 1.0f), 0.85f);
        }

        uint3 rgb = uint3(saturate(col) * 255.0f + 0.5f);
        uint idx = y * pc.out_w + x;
        rgba_out[idx] = rgb.x | (rgb.y << 8u) | (rgb.z << 16u) | (255u << 24u);
    }
    """
    render_kern = pahoe.compile_kernel(_MAXWELL_RENDER_SLANG, entry="render_main", device=device)

    engine = {
        "lock": threading.Lock(),
        "mode": "forward",
        "mode_prev": None,
        "playing": True,
        "optimizing": False,
        "target_fps": 60,
        "wavelength": 12.0,
        "dn": 0.79,
        "eps_hi": (1.0 + 0.79) ** 2,
        "fwd_steps": 2,
        "source_phase_deg": 0.0,
        "field_view": "intensity",
        "lr": 0.08,
        "target_ratio": 0.5,
        "binarize": 0.0,
        "aux_view": "eps",
        "fps_ema": 60.0,
        "gpu_ms": 0.0,
        "fwd_reset": True,
        "fwd_step": 0,
        "eps_dirty": True,
        "design_reset": True,
        "inv_physics": None,
        "inv_needs_forward": True,
        "p0_total": None,
        "power_top": 0.0,
        "power_bottom": 0.0,
        "gain": 1.0,
        "opt_step": 0,
        "grad_np": zero_grid.copy(),
        "eps_np": _build_eps(_rho_init, (1.0 + 0.79) ** 2),
        "rho_np": _rho_init.copy(),
    }

    def _omega_locked() -> float:
        return 2.0 * math.pi / max(float(engine["wavelength"]), 1e-3)

    def _publish_design_locked() -> None:
        eps_hi = float(engine["eps_hi"])
        eps_np = _build_eps(engine["rho_np"], eps_hi)
        engine["eps_np"] = eps_np
        b_eps.upload(eps_np)

    def _run_inverse_forward_locked(omega: float) -> None:
        for t in range(STEPS):
            ramp = min(1.0, (t + 1) / 8.0)
            amp = ramp * math.sin(omega * (t + 1))
            pc = struct.pack("<IIIIIfff", SIM_W, SIM_H, PAD, SRC_X, SRC_Y, DT, amp, SIGMA2)
            k_h.dispatch([ez_hist[t], hx_hist[t], hy_hist[t], b_eps, hx_hist[t + 1], hy_hist[t + 1]], GRID_2D, push=pc)
            k_e.dispatch([ez_hist[t], hx_hist[t + 1], hy_hist[t + 1], b_eps, ez_hist[t + 1], ez_hist[t + 1]], GRID_2D, push=pc)

    def _compute_powers_locked() -> tuple[float, float]:
        p_top = 0.0
        p_bottom = 0.0
        for t in range(WIN_START, STEPS + 1):
            arr = ez_hist[t].to_numpy()
            p_top += float(np.sum(port_top * arr * arr))
            p_bottom += float(np.sum(port_bottom * arr * arr))
        return p_top / WIN_LEN, p_bottom / WIN_LEN

    def _update_gain_locked(p_top: float, p_bottom: float) -> None:
        engine["power_top"] = p_top
        engine["power_bottom"] = p_bottom
        p0 = engine["p0_total"]
        engine["gain"] = (p_top + p_bottom) / max(p0, 1e-12) if p0 is not None else 1.0

    def _reset_design_locked(omega: float) -> None:
        engine["rho_np"] = _rho_init.copy()
        engine["eps_hi"] = (1.0 + float(engine["dn"])) ** 2
        _publish_design_locked()
        b_adam_m.upload(zero_grid)
        b_adam_v.upload(zero_grid)
        engine["opt_step"] = 0
        engine["grad_np"] = zero_grid.copy()
        b_grad_view.upload(zero_grid)
        engine["inv_physics"] = (omega, float(engine["eps_hi"]))
        engine["eps_dirty"] = False
        _run_inverse_forward_locked(omega)
        p_top, p_bottom = _compute_powers_locked()
        engine["p0_total"] = p_top + p_bottom
        _update_gain_locked(p_top, p_bottom)
        engine["gain"] = 1.0
        engine["inv_needs_forward"] = False

    def _refresh_inverse_forward_locked(omega: float) -> None:
        _run_inverse_forward_locked(omega)
        p_top, p_bottom = _compute_powers_locked()
        _update_gain_locked(p_top, p_bottom)
        engine["inv_needs_forward"] = False

    def _run_inverse_step_locked(omega: float) -> None:
        _run_inverse_forward_locked(omega)
        p_top, p_bottom = _compute_powers_locked()
        _update_gain_locked(p_top, p_bottom)

        ratio = float(np.clip(engine["target_ratio"], 0.05, 0.95))
        total = p_top + p_bottom + 1e-30
        q = p_top / total
        dq = q - ratio
        dl_dpt = -1.0 + BETA_SPLIT * (dq * dq + 2.0 * dq * (1.0 - q))
        dl_dpb = -1.0 + BETA_SPLIT * (dq * dq - 2.0 * dq * q)
        pmask_eff = ((-dl_dpt) * port_top + (-dl_dpb) * port_bottom).astype(np.float32)
        b_pmask.upload(pmask_eff)

        pc_bwd = struct.pack("<IIIIIfff", SIM_W, SIM_H, PAD, 0, 0, DT, 0.0, 1.0)
        pc_zero = struct.pack("<Ifff", N_CELLS, 0.0, 0.0, 0.0)
        pc_loss = struct.pack("<Ifff", N_CELLS, -2.0 / WIN_LEN, 0.0, 0.0)

        k_z.dispatch([b_eps, b_eps, g_ez, g_hx], GRID_1D, push=pc_zero)
        k_z.dispatch([b_eps, b_eps, g_hy, g_eps], GRID_1D, push=pc_zero)
        cez, chx, chy = g_ez, g_hx, g_hy
        nez, nhx, nhy = g_ez2, g_hx2, g_hy2
        for t in range(STEPS - 1, -1, -1):
            if t + 1 >= WIN_START:
                k_ia.dispatch([ez_hist[t + 1], b_pmask, cez, cez], GRID_1D, push=pc_loss)
            k_z.dispatch([b_eps, b_eps, nez, nhx], GRID_1D, push=pc_zero)
            k_z.dispatch([b_eps, b_eps, nhy, nhy], GRID_1D, push=pc_zero)
            k_eb.dispatch(
                [hx_hist[t + 1], hy_hist[t + 1], b_eps, cez, nez, chx, chy, g_eps],
                GRID_2D,
                push=pc_bwd,
            )
            k_hb.dispatch([chx, chy, b_eps, cez, nez, nhx, nhy, g_eps], GRID_2D, push=pc_bwd)
            cez, chx, chy, nez, nhx, nhy = nez, nhx, nhy, cez, chx, chy
        k_mg.dispatch([b_eps, b_dmask, g_eps, g_eps], GRID_1D, push=pc_zero)
        engine["grad_np"] = g_eps.to_numpy().copy()
        b_grad_view.upload(engine["grad_np"])

        next_step = int(engine["opt_step"]) + 1
        bc1 = 1.0 - 0.9 ** next_step
        bc2 = 1.0 - 0.999 ** next_step
        k_adam.dispatch(
            [b_eps, g_eps, b_adam_m, b_adam_v],
            GRID_1D,
            push=struct.pack("<Ifff", N_CELLS, float(engine["lr"]), bc1, bc2),
        )
        eps_lo = 1.0
        eps_hi = float(engine["eps_hi"])
        k_ce.dispatch(
            [b_eps, b_dmask, b_eps, b_eps],
            GRID_1D,
            push=struct.pack("<Ifff", N_CELLS, 0.0, eps_lo, eps_hi),
        )

        eps_after = b_eps.to_numpy().copy()
        design = np.clip(
            (eps_after[YP_A:YP_B, XP_A:XP_B] - eps_lo) / max(eps_hi - eps_lo, 1e-6),
            0.0,
            1.0,
        )
        strength = float(np.clip(engine["binarize"], 0.0, 1.0))
        if strength > 1e-6:
            padded = np.pad(design, 1, mode="edge")
            blur = (
                4.0 * padded[1:-1, 1:-1]
                + 2.0 * (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:])
                + padded[:-2, :-2]
                + padded[:-2, 2:]
                + padded[2:, :-2]
                + padded[2:, 2:]
            ) / 16.0
            design = (1.0 - 0.5 * strength) * design + 0.5 * strength * blur
            design = np.clip(0.5 + (design - 0.5) * (1.0 + 8.0 * strength), 0.0, 1.0)
            rho_new = engine["rho_np"].copy()
            rho_new[YP_A:YP_B, XP_A:XP_B] = design
            engine["rho_np"] = rho_new
            _publish_design_locked()
        else:
            rho_new = engine["rho_np"].copy()
            rho_new[YP_A:YP_B, XP_A:XP_B] = design
            engine["rho_np"] = rho_new
            engine["eps_np"] = eps_after

        engine["opt_step"] = next_step
        engine["inv_needs_forward"] = True

    def render_one_frame() -> bytes:
        with engine["lock"]:
            t0 = time.perf_counter()
            mode = str(engine["mode"])
            if engine["mode_prev"] != mode:
                if mode == "forward":
                    engine["optimizing"] = False
                    engine["fwd_reset"] = True
                    engine["eps_dirty"] = True
                else:
                    engine["inv_needs_forward"] = True
                engine["mode_prev"] = mode

            omega = _omega_locked()
            eps_hi = (1.0 + float(engine["dn"])) ** 2
            engine["eps_hi"] = eps_hi

            if mode == "forward":
                if engine["design_reset"]:
                    engine["rho_np"] = _rho_init.copy()
                    engine["p0_total"] = None
                    engine["opt_step"] = 0
                    engine["grad_np"] = zero_grid.copy()
                    b_grad_view.upload(zero_grid)
                    engine["design_reset"] = False
                    engine["eps_dirty"] = True
                    engine["inv_physics"] = None
                if engine["eps_dirty"]:
                    _publish_design_locked()
                    engine["eps_dirty"] = False
                if engine["fwd_reset"]:
                    for buf in fwd_bufs:
                        buf.upload(zero_grid)
                    engine["fwd_step"] = 0
                    engine["fwd_reset"] = False
                if engine["playing"]:
                    n_steps = int(engine["fwd_steps"])
                    phase = math.radians(float(engine["source_phase_deg"]))
                    for _ in range(n_steps):
                        t = int(engine["fwd_step"])
                        amp = min(1.0, (t + 1) / 8.0) * math.sin(omega * (t + 1) + phase)
                        pc = struct.pack("<IIIIIfff", SIM_W, SIM_H, PAD, SRC_X, SRC_Y, DT, amp, SIGMA2)
                        ea, hxa, hya, eb, hxb, hyb = fwd_bufs
                        k_h.dispatch([ea, hxa, hya, b_eps, hxb, hyb], GRID_2D, push=pc)
                        k_e.dispatch([ea, hxb, hyb, b_eps, eb, eb], GRID_2D, push=pc)
                        fwd_bufs[:] = [eb, hxb, hyb, ea, hxa, hya]
                        engine["fwd_step"] = t + 1
                ez_np = fwd_bufs[0].to_numpy()
                if str(engine["field_view"]) == "signed":
                    wave_scale = max(float(np.abs(ez_np).max()), 1e-9)
                    field_flag = 1
                else:
                    wave_scale = max(float(np.square(ez_np).max()), 1e-12)
                    field_flag = 0
                pc_r = struct.pack(
                    "<IIIIIIIfff",
                    480,
                    480,
                    SIM_W,
                    SIM_H,
                    0,
                    field_flag,
                    0,
                    float(eps_hi),
                    wave_scale,
                    1.0,
                )
                grid_r = ((480 + 15) // 16, (480 + 15) // 16, 1)
                render_kern.dispatch([fwd_bufs[0], b_eps, b_grad_view, render_fwd_buf], grid_r, push=pc_r)
                rgba = render_fwd_buf.to_numpy().view(np.uint8).reshape(480, 480, 4)
                gpu_ms = (time.perf_counter() - t0) * 1000.0
                engine["gpu_ms"] = gpu_ms
                fps_val = engine["fps_ema"]
                playing_val = bool(engine["playing"])
                fwd_step_val = int(engine["fwd_step"])
                wavelength_val = float(engine["wavelength"])
                dn_val = float(engine["dn"])
            else:
                if (
                    engine["inv_physics"] != (omega, eps_hi)
                    or engine["design_reset"]
                    or engine["p0_total"] is None
                ):
                    _reset_design_locked(omega)
                    engine["design_reset"] = False
                elif engine["optimizing"]:
                    _run_inverse_step_locked(omega)
                elif engine["inv_needs_forward"]:
                    _refresh_inverse_forward_locked(omega)
                ez_np = ez_hist[STEPS].to_numpy()
                if str(engine["field_view"]) == "signed":
                    wave_scale = max(float(np.abs(ez_np).max()), 1e-9)
                    field_flag = 1
                else:
                    wave_scale = max(float(np.square(ez_np).max()), 1e-12)
                    field_flag = 0
                aux_view_str = str(engine["aux_view"])
                if aux_view_str == "grad":
                    grad_vals = np.abs(engine["grad_np"][design_mask > 0.5])
                    aux_scale = max(float(np.percentile(grad_vals, 95)) if grad_vals.size else 1.0, 1e-9)
                    aux_flag = 1
                else:
                    aux_scale = 1.0
                    aux_flag = 0
                pc_r = struct.pack(
                    "<IIIIIIIfff",
                    640,
                    320,
                    SIM_W,
                    SIM_H,
                    1,
                    field_flag,
                    aux_flag,
                    float(eps_hi),
                    wave_scale,
                    aux_scale,
                )
                grid_r = ((640 + 15) // 16, (320 + 15) // 16, 1)
                render_kern.dispatch([ez_hist[STEPS], b_eps, b_grad_view, render_inv_buf], grid_r, push=pc_r)
                rgba = render_inv_buf.to_numpy().view(np.uint8).reshape(320, 640, 4)
                gpu_ms = (time.perf_counter() - t0) * 1000.0
                engine["gpu_ms"] = gpu_ms
                fps_val = engine["fps_ema"]
                optimizing_val = bool(engine["optimizing"])
                opt_step_val = int(engine["opt_step"])
                gain_val = float(engine["gain"])
                p_top_val = float(engine["power_top"])
                p_bot_val = float(engine["power_bottom"])
                total_val = p_top_val + p_bot_val
                top_pct = 100.0 * p_top_val / total_val if total_val > 1e-30 else 50.0
                bot_pct = 100.0 - top_pct

        if mode == "forward":
            status = f"{fps_val:.1f} FPS" if playing_val else "PAUSED"
            hud = (
                f"{status}  |  Forward  |  lam={wavelength_val:.1f} dn={dn_val:.2f}  |  "
                f"step={fwd_step_val:,}  |  GPU {gpu_ms:.2f} ms"
            )
        else:
            gain_str = f"{gain_val:,.0f}x" if gain_val >= 100.0 else f"{gain_val:.1f}x"
            status = "OPT" if optimizing_val else "INV"
            hud = (
                f"{fps_val:.1f} FPS  |  {status}  |  step={opt_step_val}  |  gain={gain_str}  |  "
                f"top={top_pct:.0f}% bot={bot_pct:.0f}%  |  GPU {gpu_ms:.2f} ms"
            )
        return encode_rgba_jpeg(rgba, hud=hud, quality=86)

    stream_port = start_mjpeg_server(render_one_frame, engine)
    return engine, info, render_one_frame, stream_port


@app.cell
def _(info, mo):
    mo.md(
        f"""
        # pahoehoe — Live Maxwell FDTD Inverse Silicon Photonics

        Pure Slang 2D TMz Yee-grid FDTD + interactive Slang `bwd_diff()` inverse design streaming live from
        **`{info.name}`** (`{info.driver_name}`). **Forward Wave** runs continuous 60 FPS interference
        through the silicon mask; **Live Inverse Design** runs one full unrolled adjoint + Adam step
        per rendered frame so the permittivity structure evolves while optical port power climbs.

        **What this demonstrates:** the adjoint topology-optimization loop behind compact silicon-photonic
        devices (beam splitters, mode converters, wavelength multiplexers): a forward Maxwell solve, a
        reverse-mode gradient `∂L/∂ε` from Slang `bwd_diff`, and a gradient optimizer shaping the
        permittivity map. This normalized 2D 40×40 TMz model is a teaching/benchmark scale, not a 3D
        foundry signoff solver.
        """
    )
    return


@app.cell
def _(mo):
    mode = mo.ui.dropdown(
        options={"Forward Wave (60 FPS)": "forward", "Live Inverse Design (bwd_diff)": "inverse"},
        value="Forward Wave (60 FPS)",
        label="Mode",
    )
    play_toggle = mo.ui.switch(value=True, label="Play / Pause (forward wave)")
    optimize_btn = mo.ui.run_button(label="Optimize")
    stop_btn = mo.ui.run_button(label="Pause Optimization")
    reset_design_btn = mo.ui.run_button(label="Reset Design", kind="warn")
    wavelength = mo.ui.slider(
        8.0, 18.0, step=0.5, value=12.0, show_value=True, full_width=True, label="Wavelength λ (cells)"
    )
    dn = mo.ui.slider(
        0.40, 1.20, step=0.01, value=0.79, show_value=True, full_width=True, label="Index contrast Δn"
    )
    fwd_steps = mo.ui.slider(
        1, 8, step=1, value=2, show_value=True, full_width=True, label="Steps / frame (forward)"
    )
    source_phase = mo.ui.slider(
        0, 360, step=15, value=0, show_value=True, full_width=True, label="Source phase (°)"
    )
    field_view = mo.ui.dropdown(
        options={"|Ez|² intensity": "intensity", "Ez signed": "signed"},
        value="|Ez|² intensity",
        label="Field view",
    )
    lr = mo.ui.slider(
        0.01, 0.20, step=0.005, value=0.08, show_value=True, full_width=True, label="Adam learning rate"
    )
    target_split = mo.ui.slider(
        50, 90, step=5, value=50, show_value=True, full_width=True, label="Top-port target split (%)"
    )
    binarize = mo.ui.slider(
        0.0, 1.0, step=0.05, value=0.0, show_value=True, full_width=True, label="Binarization / filter"
    )
    aux_view = mo.ui.dropdown(
        options={"Permittivity ε": "eps", "Gradient ∂L/∂ε": "grad"},
        value="Permittivity ε",
        label="Right panel (inverse)",
    )
    return (
        aux_view,
        binarize,
        dn,
        field_view,
        fwd_steps,
        lr,
        mode,
        optimize_btn,
        play_toggle,
        reset_design_btn,
        source_phase,
        stop_btn,
        target_split,
        wavelength,
    )


@app.cell
def _(
    aux_view,
    binarize,
    dn,
    engine,
    field_view,
    fwd_steps,
    lr,
    mode,
    optimize_btn,
    play_toggle,
    reset_design_btn,
    source_phase,
    stop_btn,
    target_split,
    wavelength,
):
    with engine["lock"]:
        new_mode = str(mode.value)
        engine["mode"] = new_mode
        engine["playing"] = bool(play_toggle.value)
        engine["field_view"] = str(field_view.value)
        engine["aux_view"] = str(aux_view.value)
        new_wavelength = float(wavelength.value)
        if abs(new_wavelength - float(engine["wavelength"])) > 1e-9:
            engine["wavelength"] = new_wavelength
        new_dn = float(dn.value)
        if abs(new_dn - float(engine["dn"])) > 1e-9:
            engine["dn"] = new_dn
            engine["eps_dirty"] = True
        engine["fwd_steps"] = int(fwd_steps.value)
        engine["source_phase_deg"] = float(source_phase.value)
        engine["lr"] = float(lr.value)
        engine["target_ratio"] = float(target_split.value) / 100.0
        engine["binarize"] = float(binarize.value)
        if new_mode != "inverse":
            engine["optimizing"] = False
        else:
            if optimize_btn.value:
                engine["optimizing"] = True
            if stop_btn.value:
                engine["optimizing"] = False
        if reset_design_btn.value:
            engine["design_reset"] = True
            engine["optimizing"] = False
    return


@app.cell
def _(
    aux_view,
    binarize,
    dn,
    engine,
    field_view,
    fwd_steps,
    lr,
    mode,
    mo,
    optimize_btn,
    play_toggle,
    render_one_frame,
    reset_design_btn,
    source_phase,
    stop_btn,
    stream_html,
    stream_port,
    target_split,
    wavelength,
):
    if not mo.running_in_notebook():
        _jpg = render_one_frame()
        if engine["mode"] == "inverse":
            print(
                f"[maxwell_photonics] mode=inverse step={engine['opt_step']} gain={engine['gain']:.2f}x "
                f"gpu={engine['gpu_ms']:.2f} ms jpeg={len(_jpg)} bytes"
            )
        else:
            print(
                f"[maxwell_photonics] mode=forward step={engine['fwd_step']} gpu={engine['gpu_ms']:.2f} ms "
                f"jpeg={len(_jpg)} bytes"
            )
        print("Launch interactive app: pixi run app-maxwell  (or: marimo run apps/maxwell_photonics.py)")

    _view_w, _view_h = (640, 320) if mode.value == "inverse" else (480, 480)
    stream_view = mo.Html(stream_html(stream_port, _view_w, _view_h))
    controls = mo.vstack(
        [
            mode,
            play_toggle,
            mo.md("**Forward wave**"),
            mo.hstack([wavelength, dn], widths="equal", gap=1.0),
            mo.hstack([fwd_steps, source_phase], widths="equal", gap=1.0),
            field_view,
            mo.md("**Live inverse design (`bwd_diff`)**"),
            mo.hstack([optimize_btn, stop_btn], justify="start", align="center", gap=0.75),
            reset_design_btn,
            mo.hstack([lr, target_split], widths="equal", gap=1.0),
            mo.hstack([binarize, aux_view], widths="equal", gap=1.0),
        ],
        gap=0.45,
    )
    mo.hstack([stream_view, controls], align="start", gap=1.5)
    return


if __name__ == "__main__":
    app.run()
