import marimo

__generated_with = "0.23.1"
app = marimo.App(width="medium", app_title="pahoehoe — 60 FPS GPU N-Body Galaxy Simulator")


@app.cell
def _():
    import struct
    import threading
    import time

    import marimo as mo
    import numpy as np
    import pahoe
    from _stream import encode_rgba_jpeg, start_mjpeg_server, stream_html

    return encode_rgba_jpeg, mo, np, pahoe, start_mjpeg_server, stream_html, struct, threading, time


@app.cell
def _(encode_rgba_jpeg, np, pahoe, start_mjpeg_server, struct, threading, time):
    dev = pahoe.Device(0)
    info = dev.info()
    nbody_kern = dev.cached_kernel(
        "domains/nbody.slang",
        entry="nbody_step",
        num_buffers=4,
        push_bytes=16,
    )

    _RENDER_SLANG = """
    struct RenderPC {
        uint N;
        uint W;
        float scale_px;
        float cos_t;
        float sin_t;
        float cos_y;
        float sin_y;
        float exposure;
    };
    [[vk::push_constant]] ConstantBuffer<RenderPC> pc;

    [[vk::binding(0, 0)]] StructuredBuffer<float4> pos;
    [[vk::binding(1, 0)]] StructuredBuffer<float4> vel;
    [[vk::binding(2, 0)]] RWStructuredBuffer<uint> fb_r;
    [[vk::binding(3, 0)]] RWStructuredBuffer<uint> fb_g;
    [[vk::binding(4, 0)]] RWStructuredBuffer<uint> fb_b;
    [[vk::binding(5, 0)]] RWStructuredBuffer<uint> rgba_out;

    [shader("compute")]
    [numthreads(256, 1, 1)]
    void clear_fb(uint3 tid : SV_DispatchThreadID) {
        uint i = tid.x;
        if (i >= pc.W * pc.W) return;
        fb_r[i] = 0u;
        fb_g[i] = 0u;
        fb_b[i] = 0u;
    }

    float3 star_color(float speed, float mass) {
        float t = saturate(speed * 0.22f);
        float3 cool = float3(0.24f, 0.56f, 1.00f);
        float3 mid  = float3(0.62f, 0.88f, 1.00f);
        float3 warm = float3(1.00f, 0.78f, 0.44f);
        float3 col = (t < 0.5f) ? lerp(cool, mid, t * 2.0f) : lerp(mid, warm, (t - 0.5f) * 2.0f);
        if (mass > 5.0f) col = float3(1.00f, 0.90f, 0.72f);
        return col;
    }

    [shader("compute")]
    [numthreads(256, 1, 1)]
    void splat_stars(uint3 tid : SV_DispatchThreadID) {
        uint i = tid.x;
        if (i >= pc.N) return;

        float4 p = pos[i];
        float4 v = vel[i];

        float x1 = p.x * pc.cos_y - p.z * pc.sin_y;
        float z1 = p.x * pc.sin_y + p.z * pc.cos_y;
        float y2 = p.y * pc.cos_t - z1 * pc.sin_t;
        float z2 = p.y * pc.sin_t + z1 * pc.cos_t;

        float persp = 14.0f / max(14.0f - z2, 3.0f);
        float halfW = 0.5f * float(pc.W);
        float fx = x1 * pc.scale_px * persp + halfW;
        float fy = -y2 * pc.scale_px * persp + halfW;

        int cx = int(floor(fx));
        int cy = int(floor(fy));
        bool is_core = (p.w > 5.0f);
        int rad = is_core ? 8 : 3;
        if (cx < -rad || cx >= int(pc.W) + rad || cy < -rad || cy >= int(pc.W) + rad) return;

        float speed = length(v.xyz);
        float3 col = star_color(speed, p.w);
        float depth_fade = saturate(0.55f + 0.45f * persp);
        float base_amp = (is_core ? 5200.0f : 340.0f) * depth_fade;
        float inv_core2 = is_core ? 0.14f : 1.15f;
        float inv_halo2 = is_core ? 0.032f : 0.22f;

        for (int dy = -rad; dy <= rad; ++dy) {
            int y = cy + dy;
            if (y < 0 || y >= int(pc.W)) continue;
            float fdy = float(y) - fy;
            for (int dx = -rad; dx <= rad; ++dx) {
                int x = cx + dx;
                if (x < 0 || x >= int(pc.W)) continue;
                float fdx = float(x) - fx;
                float d2 = fdx * fdx + fdy * fdy;

                float g = exp(-d2 * inv_core2) + 0.28f * exp(-d2 * inv_halo2);
                if (g < 0.004f) continue;

                uint idx = uint(y) * pc.W + uint(x);
                float amp = base_amp * g;
                InterlockedAdd(fb_r[idx], uint(col.x * amp));
                InterlockedAdd(fb_g[idx], uint(col.y * amp));
                InterlockedAdd(fb_b[idx], uint(col.z * amp));
            }
        }
    }

    float3 aces_tonemap(float3 x) {
        return saturate((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
    }

    [shader("compute")]
    [numthreads(256, 1, 1)]
    void tonemap(uint3 tid : SV_DispatchThreadID) {
        uint i = tid.x;
        uint total = pc.W * pc.W;
        if (i >= total) return;

        uint y = i / pc.W;
        uint x = i - y * pc.W;
        float2 uv = (float2(float(x), float(y)) / float(pc.W)) * 2.0f - 1.0f;
        float vig = saturate(1.0f - 0.35f * dot(uv, uv));
        float3 bg = float3(0.012f, 0.018f, 0.042f) * vig;

        float3 hdr = float3(float(fb_r[i]), float(fb_g[i]), float(fb_b[i])) * (pc.exposure / 255.0f);
        float3 mapped = aces_tonemap(bg + hdr);
        float3 srgb = pow(max(mapped, float3(0.0f)), float3(1.0f / 2.2f));
        uint r8 = uint(saturate(srgb.x) * 255.0f + 0.5f);
        uint g8 = uint(saturate(srgb.y) * 255.0f + 0.5f);
        uint b8 = uint(saturate(srgb.z) * 255.0f + 0.5f);
        rgba_out[i] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
    }
    """

    _BLOOM_DOWN_SLANG = """
    [[vk::binding(0, 0)]] ByteAddressBuffer FB_R;
    [[vk::binding(1, 0)]] ByteAddressBuffer FB_G;
    [[vk::binding(2, 0)]] ByteAddressBuffer FB_B;
    [[vk::binding(3, 0)]] RWStructuredBuffer<float4> OUT4;

    struct BloomPC {
        uint W;
        uint BW;
        float exposure;
        float threshold;
        float strength;
        float pad0;
        float pad1;
        float pad2;
    };
    [[vk::push_constant]] ConstantBuffer<BloomPC> pc;

    [shader("compute")]
    [numthreads(256, 1, 1)]
    void bloom_downsample(uint3 tid : SV_DispatchThreadID) {
        uint i = tid.x;
        if (i >= pc.BW * pc.BW) return;
        uint bx = i % pc.BW;
        uint by = i / pc.BW;
        float3 acc = float3(0.0f);
        for (uint dy = 0u; dy < 4u; ++dy) {
            for (uint dx = 0u; dx < 4u; ++dx) {
                uint idx = (by * 4u + dy) * pc.W + (bx * 4u + dx);
                float3 hdr = float3(
                    float(FB_R.Load(idx * 4u)),
                    float(FB_G.Load(idx * 4u)),
                    float(FB_B.Load(idx * 4u))
                ) * (pc.exposure / 255.0f);
                acc += max(hdr - pc.threshold, float3(0.0f));
            }
        }
        acc *= (1.0f / 16.0f);
        OUT4[i] = float4(acc, 0.0f);
    }
    """

    _BLOOM_BLUR_SLANG = """
    [[vk::binding(0, 0)]] StructuredBuffer<float4> IN4;
    [[vk::binding(1, 0)]] RWStructuredBuffer<float4> OUT4;

    struct BlurPC {
        uint BW;
        uint dir;
        uint pad0;
        uint pad1;
    };
    [[vk::push_constant]] ConstantBuffer<BlurPC> pc;

    [shader("compute")]
    [numthreads(256, 1, 1)]
    void bloom_blur(uint3 tid : SV_DispatchThreadID) {
        uint i = tid.x;
        if (i >= pc.BW * pc.BW) return;
        int bx = int(i % pc.BW);
        int by = int(i / pc.BW);
        int lim = int(pc.BW) - 1;
        const float SIGMA = 4.0f;
        const float INV2S2 = 1.0f / (2.0f * SIGMA * SIGMA);
        float3 acc = float3(0.0f);
        float wsum = 0.0f;
        for (int k = -6; k <= 6; ++k) {
            int sx = bx;
            int sy = by;
            if (pc.dir == 0u) sx = clamp(bx + k, 0, lim);
            else sy = clamp(by + k, 0, lim);
            float w = exp(-float(k * k) * INV2S2);
            acc += IN4[uint(sy * int(pc.BW) + sx)].xyz * w;
            wsum += w;
        }
        acc *= (1.0f / wsum);
        OUT4[i] = float4(acc, 0.0f);
    }
    """

    _BLOOM_COMP_SLANG = """
    [[vk::binding(0, 0)]] ByteAddressBuffer FB_R;
    [[vk::binding(1, 0)]] ByteAddressBuffer FB_G;
    [[vk::binding(2, 0)]] ByteAddressBuffer FB_B;
    [[vk::binding(3, 0)]] StructuredBuffer<float4> BL4;
    [[vk::binding(4, 0)]] RWStructuredBuffer<uint> RGBA_OUT;

    struct CompPC {
        uint W;
        uint BW;
        float exposure;
        float strength;
    };
    [[vk::push_constant]] ConstantBuffer<CompPC> pc;

    float3 aces_bloom(float3 x) {
        return saturate((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
    }

    float3 bloom_bilerp4(StructuredBuffer<float4> t, uint bw, float fx, float fy) {
        float maxc = float(bw - 1u);
        fx = clamp(fx, 0.0f, maxc);
        fy = clamp(fy, 0.0f, maxc);
        uint x0 = uint(floor(fx));
        uint y0 = uint(floor(fy));
        uint x1 = min(x0 + 1u, bw - 1u);
        uint y1 = min(y0 + 1u, bw - 1u);
        float tx = fx - float(x0);
        float ty = fy - float(y0);
        float3 a = lerp(t[y0 * bw + x0].xyz, t[y0 * bw + x1].xyz, tx);
        float3 b = lerp(t[y1 * bw + x0].xyz, t[y1 * bw + x1].xyz, tx);
        return lerp(a, b, ty);
    }

    [shader("compute")]
    [numthreads(256, 1, 1)]
    void bloom_tonemap(uint3 tid : SV_DispatchThreadID) {
        uint i = tid.x;
        if (i >= pc.W * pc.W) return;
        uint y = i / pc.W;
        uint x = i - y * pc.W;
        float2 uv = (float2(float(x), float(y)) / float(pc.W)) * 2.0f - 1.0f;
        float vig = saturate(1.0f - 0.35f * dot(uv, uv));
        float3 bg = float3(0.012f, 0.018f, 0.042f) * vig;
        float fx = (float(x) + 0.5f) * 0.25f - 0.5f;
        float fy = (float(y) + 0.5f) * 0.25f - 0.5f;
        float3 hdr = float3(
            float(FB_R.Load(i * 4u)),
            float(FB_G.Load(i * 4u)),
            float(FB_B.Load(i * 4u))
        ) * (pc.exposure / 255.0f);
        float3 bloom = bloom_bilerp4(BL4, pc.BW, fx, fy) * pc.strength;
        float3 mapped = aces_bloom(bg + hdr + bloom);
        float3 srgb = pow(max(mapped, float3(0.0f)), float3(1.0f / 2.2f));
        uint r8 = uint(saturate(srgb.x) * 255.0f + 0.5f);
        uint g8 = uint(saturate(srgb.y) * 255.0f + 0.5f);
        uint b8 = uint(saturate(srgb.z) * 255.0f + 0.5f);
        RGBA_OUT[i] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
    }
    """

    clear_kern = pahoe.compile_kernel(_RENDER_SLANG, entry="clear_fb", device=dev)
    splat_kern = pahoe.compile_kernel(_RENDER_SLANG, entry="splat_stars", device=dev)
    tonemap_kern = pahoe.compile_kernel(_RENDER_SLANG, entry="tonemap", device=dev)
    bloom_down_kern = pahoe.compile_kernel(_BLOOM_DOWN_SLANG, entry="bloom_downsample", device=dev)
    bloom_blur_kern = pahoe.compile_kernel(_BLOOM_BLUR_SLANG, entry="bloom_blur", device=dev)
    bloom_comp_kern = pahoe.compile_kernel(_BLOOM_COMP_SLANG, entry="bloom_tonemap", device=dev)

    W_IMG = 560
    BW_IMG = W_IMG // 4
    fb_r = dev.buffer((W_IMG * W_IMG,), "uint32")
    fb_g = dev.buffer((W_IMG * W_IMG,), "uint32")
    fb_b = dev.buffer((W_IMG * W_IMG,), "uint32")
    rgba_buf = dev.buffer((W_IMG * W_IMG,), "uint32")
    # Packed float4 RGBA bloom ping-pong buffers (quarter resolution, ~78 KB each).
    bloom_a = dev.buffer((BW_IMG * BW_IMG, 4), np.float32)
    bloom_b = dev.buffer((BW_IMG * BW_IMG, 4), np.float32)

    def _init_particles(preset_name: str, n_val: int, g_init: float):
        rng = np.random.default_rng(42)
        pos = np.zeros((n_val, 4), dtype=np.float32)
        vel = np.zeros((n_val, 4), dtype=np.float32)
        if preset_name == "twin_galaxies":
            half = n_val // 2
            for g_idx, (cx, cy, cz, vx0, vy0, tilt) in enumerate(
                [(-2.4, -0.7, 0.0, 0.42, 0.22, 0.35), (2.4, 0.7, 0.0, -0.42, -0.22, -0.45)]
            ):
                s = g_idx * half
                e = n_val if g_idx == 1 else half
                m_cnt = e - s
                r = np.clip(rng.exponential(scale=1.1, size=m_cnt).astype(np.float32) + 0.12, 0.12, 3.8)
                ang = rng.uniform(0.0, 2.0 * np.pi, size=m_cnt).astype(np.float32)
                x_loc = r * np.cos(ang)
                y_loc = r * np.sin(ang)
                z_loc = rng.normal(0.0, 0.08, size=m_cnt).astype(np.float32)
                v_orb = np.sqrt(g_init * 22.0 / np.sqrt(r * r + 0.35)).astype(np.float32)
                vx_loc = -v_orb * np.sin(ang)
                vy_loc = v_orb * np.cos(ang)
                ct, st = float(np.cos(tilt)), float(np.sin(tilt))
                pos[s:e, 0] = cx + x_loc
                pos[s:e, 1] = cy + y_loc * ct - z_loc * st
                pos[s:e, 2] = cz + y_loc * st + z_loc * ct
                pos[s:e, 3] = rng.uniform(0.005, 0.025, size=m_cnt).astype(np.float32)
                pos[s, 0:3] = [cx, cy, cz]
                pos[s, 3] = 18.0
                vel[s:e, 0] = vx0 + vx_loc
                vel[s:e, 1] = vy0 + vy_loc * ct
                vel[s:e, 2] = vy_loc * st
                vel[s, 0:3] = [vx0, vy0, 0.0]
        elif preset_name == "spiral_disk":
            r = np.clip(rng.exponential(scale=1.6, size=n_val).astype(np.float32) + 0.15, 0.15, 5.2)
            ang = rng.uniform(0.0, 2.0 * np.pi, size=n_val).astype(np.float32)
            pos[:, 0] = r * np.cos(ang)
            pos[:, 1] = r * np.sin(ang)
            pos[:, 2] = rng.normal(0.0, 0.10, size=n_val).astype(np.float32)
            pos[:, 3] = rng.uniform(0.008, 0.03, size=n_val).astype(np.float32)
            pos[0, :3] = 0.0
            pos[0, 3] = 30.0
            v_orb = np.sqrt(g_init * 34.0 / np.sqrt(r * r + 0.3)).astype(np.float32)
            vel[:, 0] = -v_orb * np.sin(ang)
            vel[:, 1] = v_orb * np.cos(ang)
            vel[0, :3] = 0.0
        else:
            u = rng.uniform(0.01, 0.99, size=n_val).astype(np.float32)
            r = np.clip(1.6 / np.sqrt(u ** (-2.0 / 3.0) - 1.0), 0.05, 5.0)
            phi = rng.uniform(0.0, 2.0 * np.pi, size=n_val).astype(np.float32)
            cos_t = rng.uniform(-1.0, 1.0, size=n_val).astype(np.float32)
            sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
            pos[:, 0] = r * sin_t * np.cos(phi)
            pos[:, 1] = r * sin_t * np.sin(phi)
            pos[:, 2] = r * cos_t
            pos[:, 3] = rng.uniform(0.01, 0.05, size=n_val).astype(np.float32)
            vel[:, :3] = rng.normal(0.0, 0.65, size=(n_val, 3)).astype(np.float32)
        return (
            dev.from_numpy(pos.reshape(-1)),
            dev.from_numpy(vel.reshape(-1)),
            dev.buffer((n_val * 4,), np.float32),
            dev.buffer((n_val * 4,), np.float32),
        )

    # Shared engine state mutated by sliders, read at 60 FPS by the GPU render loop
    engine = {
        "lock": threading.Lock(),
        "playing": True,
        "preset": "twin_galaxies",
        "N": 2048,
        "substeps": 2,
        "dt": 0.010,
        "G": 1.0,
        "eps": 0.18,
        "tilt": 30.0,
        "zoom": 1.25,
        "exposure": 1.0,
        "bloom": True,
        "bloom_strength": 0.45,
        "target_fps": 60,
        "reset_needed": True,
        "step": 0,
        "fps_ema": 60.0,
        "gpu_ms": 0.0,
        "p_a": None,
        "v_a": None,
        "p_b": None,
        "v_b": None,
    }

    def render_one_frame() -> bytes:
        with engine["lock"]:
            if engine["reset_needed"] or engine["p_a"] is None:
                p_a, v_a, p_b, v_b = _init_particles(engine["preset"], engine["N"], engine["G"])
                engine["p_a"], engine["v_a"], engine["p_b"], engine["v_b"] = p_a, v_a, p_b, v_b
                engine["step"] = 0
                engine["reset_needed"] = False

            N = engine["N"]
            playing = engine["playing"]
            k_steps = engine["substeps"] if playing else 0
            dt_val = engine["dt"]
            g_val = engine["G"]
            eps2 = engine["eps"] ** 2
            tilt_v = engine["tilt"]
            zoom_v = engine["zoom"]
            exp_v = engine["exposure"]
            use_bloom = engine["bloom"] and engine["bloom_strength"] > 0.0
            bloom_strength_v = engine["bloom_strength"]
            p_a, v_a, p_b, v_b = engine["p_a"], engine["v_a"], engine["p_b"], engine["v_b"]

            t0 = time.perf_counter()
            grid_n = ((N + 255) // 256, 1, 1)
            grid_px = ((W_IMG * W_IMG + 255) // 256, 1, 1)
            grid_bw = ((BW_IMG * BW_IMG + 255) // 256, 1, 1)
            if k_steps > 0:
                push = struct.pack("<Ifff", N, dt_val, eps2, g_val)
                for _ in range(k_steps):
                    nbody_kern.dispatch([p_a, v_a, p_b, v_b], grid_n, push=push)
                    p_a, p_b = p_b, p_a
                    v_a, v_b = v_b, v_a
                engine["p_a"], engine["v_a"], engine["p_b"], engine["v_b"] = p_a, v_a, p_b, v_b
                engine["step"] += k_steps

            cur_step = engine["step"]
            rad_t = float(np.deg2rad(tilt_v))
            rad_y = float(cur_step) * 0.003
            scale_px = (W_IMG * 0.42 * zoom_v) / 5.5
            rkw = dict(
                pos=p_a,
                vel=v_a,
                fb_r=fb_r,
                fb_g=fb_g,
                fb_b=fb_b,
                rgba_out=rgba_buf,
                N=N,
                W=W_IMG,
                scale_px=scale_px,
                cos_t=float(np.cos(rad_t)),
                sin_t=float(np.sin(rad_t)),
                cos_y=float(np.cos(rad_y)),
                sin_y=float(np.sin(rad_y)),
                exposure=exp_v,
            )
            clear_kern(**rkw, grid=grid_px)
            splat_kern(**rkw, grid=grid_n)
            if use_bloom:
                bloom_pc = struct.pack(
                    "<2I6f", W_IMG, BW_IMG, float(exp_v), 0.30, float(bloom_strength_v), 0.0, 0.0, 0.0
                )
                bloom_down_kern.dispatch([fb_r, fb_g, fb_b, bloom_a], grid_bw, push=bloom_pc)
                bloom_blur_kern.dispatch([bloom_a, bloom_b], grid_bw, push=struct.pack("<4I", BW_IMG, 0, 0, 0))
                bloom_blur_kern.dispatch([bloom_b, bloom_a], grid_bw, push=struct.pack("<4I", BW_IMG, 1, 0, 0))
                bloom_comp_kern.dispatch(
                    [fb_r, fb_g, fb_b, bloom_a, rgba_buf],
                    grid_px,
                    push=struct.pack("<2I2f", W_IMG, BW_IMG, float(exp_v), float(bloom_strength_v)),
                )
            else:
                tonemap_kern(**rkw, grid=grid_px)
            rgba = rgba_buf.to_numpy().view(np.uint8).reshape(W_IMG, W_IMG, 4)
            gpu_ms = (time.perf_counter() - t0) * 1000.0
            engine["gpu_ms"] = gpu_ms
            fps_val = engine["fps_ema"]

        status = f"{fps_val:.1f} FPS" if playing else "PAUSED"
        hud = f"{status}  |  N={N:,}  |  step={cur_step:,}  |  GPU {gpu_ms:.2f} ms"
        return encode_rgba_jpeg(rgba, hud=hud, hud_bar_height=28)

    stream_port = start_mjpeg_server(render_one_frame, engine)
    return dev, engine, info, render_one_frame, stream_port


@app.cell
def _(info, mo):
    mo.md(
        f"""
        # pahoehoe — 60 FPS Live GPU N-Body Galaxy Simulator

        Pure Slang tiled $O(N^2)$ gravity + **GPU sub-pixel anti-aliased Gaussian starfield, half-res bloom & ACES tonemapper**
        streaming live from **`{info.name}`** (`{info.driver_name}`) — zero extra dependencies.
        """
    )
    return


@app.cell
def _(mo):
    play_toggle = mo.ui.switch(value=True, label="Play / Pause")
    reset_btn = mo.ui.run_button(label="Reset")
    target_fps = mo.ui.dropdown(
        options={"60 FPS": 60, "30 FPS": 30, "15 FPS": 15},
        value="60 FPS",
        label="Target FPS",
    )
    preset = mo.ui.dropdown(
        options={
            "Colliding Twin Galaxies": "twin_galaxies",
            "Rotating Spiral Disk": "spiral_disk",
            "Plummer Star Cluster": "star_cluster",
        },
        value="Colliding Twin Galaxies",
        label="Scenario",
    )
    n_bodies = mo.ui.dropdown(
        options={"1,024": 1024, "2,048": 2048, "4,096": 4096, "8,192": 8192},
        value="2,048",
        label="Bodies (N)",
    )
    substeps = mo.ui.slider(1, 8, step=1, value=2, label="Steps / frame")
    dt = mo.ui.slider(0.002, 0.030, step=0.002, value=0.010, label="dt")
    gravity = mo.ui.slider(0.2, 3.0, step=0.1, value=1.0, label="Gravity G")
    eps = mo.ui.slider(0.05, 0.60, step=0.05, value=0.18, label="Softening ε")
    tilt_deg = mo.ui.slider(0, 85, step=5, value=30, label="Tilt (°)")
    zoom = mo.ui.slider(0.5, 2.5, step=0.1, value=1.25, label="Zoom")
    exposure = mo.ui.slider(0.3, 2.5, step=0.1, value=1.0, label="Exposure")
    bloom = mo.ui.switch(value=True, label="Bloom")
    bloom_strength = mo.ui.slider(0.0, 1.5, step=0.05, value=0.45, label="Bloom strength")
    return (
        bloom,
        bloom_strength,
        dt,
        eps,
        exposure,
        gravity,
        n_bodies,
        play_toggle,
        preset,
        reset_btn,
        substeps,
        target_fps,
        tilt_deg,
        zoom,
    )


@app.cell
def _(
    bloom,
    bloom_strength,
    dt,
    engine,
    eps,
    exposure,
    gravity,
    n_bodies,
    play_toggle,
    preset,
    reset_btn,
    substeps,
    target_fps,
    tilt_deg,
    zoom,
):
    # Push slider updates directly into the live 60 FPS GPU thread (zero page reload!)
    _reset_val = reset_btn.value
    with engine["lock"]:
        new_preset = preset.value
        new_n = int(n_bodies.value)
        if new_preset != engine["preset"] or new_n != engine["N"] or _reset_val:
            engine["preset"] = new_preset
            engine["N"] = new_n
            engine["reset_needed"] = True
        engine["playing"] = bool(play_toggle.value)
        engine["target_fps"] = int(target_fps.value)
        engine["substeps"] = int(substeps.value)
        engine["dt"] = float(dt.value)
        engine["G"] = float(gravity.value)
        engine["eps"] = float(eps.value)
        engine["tilt"] = float(tilt_deg.value)
        engine["zoom"] = float(zoom.value)
        engine["exposure"] = float(exposure.value)
        engine["bloom"] = bool(bloom.value)
        engine["bloom_strength"] = float(bloom_strength.value)
    return


@app.cell
def _(
    bloom,
    bloom_strength,
    dt,
    engine,
    eps,
    exposure,
    gravity,
    mo,
    n_bodies,
    play_toggle,
    preset,
    render_one_frame,
    reset_btn,
    stream_html,
    stream_port,
    substeps,
    target_fps,
    tilt_deg,
    zoom,
):
    if not mo.running_in_notebook():
        _jpg = render_one_frame()
        print(
            f"[nbody] preset={engine['preset']} N={engine['N']} step={engine['step']} "
            f"gpu={engine['gpu_ms']:.2f} ms jpeg={len(_jpg)} bytes"
        )

    stream_view = mo.Html(stream_html(stream_port, 560, 560))

    controls = mo.vstack(
        [
            mo.hstack([play_toggle, reset_btn], justify="start", align="center", gap=1.0),
            target_fps,
            preset,
            n_bodies,
            substeps,
            dt,
            gravity,
            eps,
            tilt_deg,
            zoom,
            exposure,
            bloom,
            bloom_strength,
        ],
        gap=0.45,
    )

    mo.hstack([stream_view, controls], align="start", gap=1.5)
    return


if __name__ == "__main__":
    app.run()
