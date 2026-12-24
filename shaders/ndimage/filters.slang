// shaders/ndimage/filters.slang — GPU 1D/2D image & signal filters (scipy.ndimage / skimage).
// Pure float32 (zero shaderFloat64/shaderInt64 required).
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 48-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer In0;
[[vk::binding(1, 0)]] ByteAddressBuffer In1;
[[vk::binding(2, 0)]] ByteAddressBuffer In2;
[[vk::binding(3, 0)]] RWByteAddressBuffer Out;

struct NdimagePC {
    uint n;       // total output elements
    uint outer;   // outer/batch size (or H for 2D)
    uint axis_len;// axis size for 1D (or W for 2D)
    uint inner;   // inner stride for 1D (or batch for 2D)
    uint k_h;     // kernel length (1D) or kernel height / radius_y (2D)
    uint k_w;     // kernel width / radius_x (2D) or order (map_coordinates)
    uint mode;    // 0=reflect, 1=nearest, 2=wrap, 3=constant (or 0=min, 1=max in morph)
    uint flags;   // bit0: flip kernel (convolve vs correlate), bit1..2: border mode override
    float cval;   // constant border fill value
    float p0;     // sigma_spatial^2 * 2 (bilateral) or coord H (map_coordinates)
    float p1;     // sigma_color^2 * 2 (bilateral) or coord W (map_coordinates)
    uint pad;
};

[[vk::push_constant]] ConstantBuffer<NdimagePC> pc;

static const uint ND_WG = 256u;

float load_f32(ByteAddressBuffer b, uint idx) { return asfloat(b.Load(idx * 4u)); }
void store_f32(RWByteAddressBuffer b, uint idx, float v) { b.Store(idx * 4u, asuint(v)); }

// Map signed index into [0, len-1]; returns -1 for constant mode out-of-bounds.
// Zero signed '%' to guarantee identical behavior across NVIDIA, RADV, and Lavapipe.
int map_coord(int idx, uint len, uint mode) {
    int n = int(len);
    if (idx >= 0 && idx < n) return idx;
    if (mode == 3u) return -1; // constant
    if (mode == 1u) return (idx < 0) ? 0 : (n - 1); // nearest
    if (mode == 2u) {
        // wrap (unsigned modulo)
        if (idx >= 0) return int(uint(idx) % len);
        uint rem = (0u - uint(idx)) % len;
        return (rem == 0u) ? 0 : int(len - rem);
    }
    // reflect: d c b a | a b c d | d c b a (scipy.ndimage default)
    uint period = 2u * len;
    uint r;
    if (idx >= 0) {
        r = uint(idx) % period;
    } else {
        uint rem = (0u - uint(idx)) % period;
        r = (rem == 0u) ? 0u : (period - rem);
    }
    if (r >= len) r = period - 1u - r;
    return int(r);
}

// 1D correlation / convolution along (outer, axis_len, inner).
[shader("compute")]
[numthreads(ND_WG, 1, 1)]
void convolve1d_f32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint inner = pc.inner;
    uint ax_len = pc.axis_len;
    uint k_len = pc.k_h;
    int origin = int(k_len / 2u);
    bool is_conv = (pc.flags & 1u) != 0u;

    uint k = i % inner;
    uint tmp = i / inner;
    int x = int(tmp % ax_len);
    uint o = tmp / ax_len;
    uint base = o * ax_len * inner + k;

    float acc = 0.0f;
    for (uint j = 0u; j < k_len; ++j) {
        int off = int(j) - origin;
        int sx = map_coord(x + off, ax_len, pc.mode);
        float sample = (sx < 0) ? pc.cval : load_f32(In0, base + uint(sx) * inner);
        uint w_idx = is_conv ? (k_len - 1u - j) : j;
        acc += sample * load_f32(In1, w_idx);
    }
    store_f32(Out, i, acc);
}

// 2D correlation / convolution over (batch=inner, H=outer, W=axis_len) with kernel (k_h, k_w).
[shader("compute")]
[numthreads(ND_WG, 1, 1)]
void convolve2d_f32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint H = pc.outer;
    uint W = pc.axis_len;
    uint HW = H * W;
    uint b = i / HW;
    uint rem = i % HW;
    int y = int(rem / W);
    int x = int(rem % W);
    uint kh = pc.k_h;
    uint kw = pc.k_w;
    int oy = int(kh / 2u);
    int ox = int(kw / 2u);
    bool is_conv = (pc.flags & 1u) != 0u;
    uint b_off = b * HW;

    float acc = 0.0f;
    for (uint ky = 0u; ky < kh; ++ky) {
        int sy = map_coord(y + int(ky) - oy, H, pc.mode);
        for (uint kx = 0u; kx < kw; ++kx) {
            int sx = map_coord(x + int(kx) - ox, W, pc.mode);
            float s = (sy < 0 || sx < 0) ? pc.cval : load_f32(In0, b_off + uint(sy) * W + uint(sx));
            uint wy = is_conv ? (kh - 1u - ky) : ky;
            uint wx = is_conv ? (kw - 1u - kx) : kx;
            acc += s * load_f32(In1, wy * kw + wx);
        }
    }
    store_f32(Out, i, acc);
}

// 2D sliding-window median filter (supports windows up to 7x7 = 49 elements via register insertion sort).
[shader("compute")]
[numthreads(ND_WG, 1, 1)]
void median_filter_2d_f32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint H = pc.outer;
    uint W = pc.axis_len;
    uint HW = H * W;
    uint b = i / HW;
    uint rem = i % HW;
    int y = int(rem / W);
    int x = int(rem % W);
    uint kh = pc.k_h;
    uint kw = pc.k_w;
    int oy = int(kh / 2u);
    int ox = int(kw / 2u);
    uint b_off = b * HW;

    float buf[49];
    uint count = 0u;
    for (uint ky = 0u; ky < kh; ++ky) {
        int sy = map_coord(y + int(ky) - oy, H, pc.mode);
        for (uint kx = 0u; kx < kw; ++kx) {
            int sx = map_coord(x + int(kx) - ox, W, pc.mode);
            float s = (sy < 0 || sx < 0) ? pc.cval : load_f32(In0, b_off + uint(sy) * W + uint(sx));
            if (count < 49u) {
                buf[count] = s;
                count += 1u;
            }
        }
    }
    // Insertion sort (tiny N, fast in registers, exact NaN-free behavior for real inputs).
    for (uint a = 1u; a < count; ++a) {
        float key = buf[a];
        int j = int(a) - 1;
        while (j >= 0 && buf[uint(j)] > key) {
            buf[uint(j + 1)] = buf[uint(j)];
            j -= 1;
        }
        buf[uint(j + 1)] = key;
    }
    // Match scipy.ndimage.median_filter: for even count, uses upper-middle rank element?
    // Actually scipy/numpy percentile rank 50% uses index (count / 2) for odd, average for even;
    // standard windows (3x3, 5x5, 7x7) are odd so both agree identically.
    uint mid = count / 2u;
    float med = ((count & 1u) != 0u) ? buf[mid] : (0.5f * (buf[mid - 1u] + buf[mid]));
    store_f32(Out, i, med);
}

// 2D greyscale minimum / maximum filter (grey_erosion / grey_dilation).
// mode: 0=min, 1=max; border mode stored in (flags >> 1) & 3.
[shader("compute")]
[numthreads(ND_WG, 1, 1)]
void rank_morph_2d_f32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint H = pc.outer;
    uint W = pc.axis_len;
    uint HW = H * W;
    uint b = i / HW;
    uint rem = i % HW;
    int y = int(rem / W);
    int x = int(rem % W);
    uint kh = pc.k_h;
    uint kw = pc.k_w;
    int oy = int(kh / 2u);
    int ox = int(kw / 2u);
    uint bmode = (pc.flags >> 1u) & 3u;
    uint b_off = b * HW;

    bool found = false;
    float best = 0.0f;
    for (uint ky = 0u; ky < kh; ++ky) {
        int sy = map_coord(y + int(ky) - oy, H, bmode);
        for (uint kx = 0u; kx < kw; ++kx) {
            int sx = map_coord(x + int(kx) - ox, W, bmode);
            float s = (sy < 0 || sx < 0) ? pc.cval : load_f32(In0, b_off + uint(sy) * W + uint(sx));
            if (!found) {
                best = s;
                found = true;
            } else if (pc.mode == 0u) {
                best = (s < best) ? s : best;
            } else {
                best = (s > best) ? s : best;
            }
        }
    }
    store_f32(Out, i, best);
}

// 2D edge-preserving bilateral filter (p0 = 2 * sigma_spatial^2, p1 = 2 * sigma_color^2).
[shader("compute")]
[numthreads(ND_WG, 1, 1)]
void bilateral_filter_2d_f32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint H = pc.outer;
    uint W = pc.axis_len;
    uint HW = H * W;
    uint b = i / HW;
    uint rem = i % HW;
    int y = int(rem / W);
    int x = int(rem % W);
    int ry = int(pc.k_h);
    int rx = int(pc.k_w);
    uint b_off = b * HW;

    float center = load_f32(In0, i);
    float inv_s = (pc.p0 > 0.0f) ? (-1.0f / pc.p0) : 0.0f;
    float inv_c = (pc.p1 > 0.0f) ? (-1.0f / pc.p1) : 0.0f;

    float num = 0.0f;
    float den = 0.0f;
    for (int dy = -ry; dy <= ry; ++dy) {
        int sy = map_coord(y + dy, H, pc.mode);
        for (int dx = -rx; dx <= rx; ++dx) {
            int sx = map_coord(x + dx, W, pc.mode);
            float s = (sy < 0 || sx < 0) ? pc.cval : load_f32(In0, b_off + uint(sy) * W + uint(sx));
            float ds2 = float(dy * dy + dx * dx);
            float dc = s - center;
            float w = exp(ds2 * inv_s + (dc * dc) * inv_c);
            num += w * s;
            den += w;
        }
    }
    store_f32(Out, i, (den > 0.0f) ? (num / den) : center);
}

// 2D map_coordinates (order=0 nearest, order=1 bilinear).
// In0: image (H=outer, W=axis_len), In1: y coords (length n), In2: x coords (length n).
[shader("compute")]
[numthreads(ND_WG, 1, 1)]
void map_coordinates_2d_f32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint H = pc.outer;
    uint W = pc.axis_len;
    float fy = load_f32(In1, i);
    float fx = load_f32(In2, i);

    if (pc.k_w == 0u) {
        int iy = map_coord(int(round(fy)), H, pc.mode);
        int ix = map_coord(int(round(fx)), W, pc.mode);
        float v = (iy < 0 || ix < 0) ? pc.cval : load_f32(In0, uint(iy) * W + uint(ix));
        store_f32(Out, i, v);
        return;
    }

    // Constant mode returns cval strictly outside [0, H-1] x [0, W-1].
    if (pc.mode == 3u && (fy < 0.0f || fy > float(H - 1u) || fx < 0.0f || fx > float(W - 1u))) {
        store_f32(Out, i, pc.cval);
        return;
    }
    int y0 = int(floor(fy));
    int x0 = int(floor(fx));
    float ty = fy - float(y0);
    float tx = fx - float(x0);
    int y1 = y0 + 1;
    int x1 = x0 + 1;

    int sy0 = map_coord(y0, H, pc.mode);
    int sy1 = map_coord(y1, H, pc.mode);
    int sx0 = map_coord(x0, W, pc.mode);
    int sx1 = map_coord(x1, W, pc.mode);

    float v00 = (sy0 < 0 || sx0 < 0) ? pc.cval : load_f32(In0, uint(sy0) * W + uint(sx0));
    float v01 = (sy0 < 0 || sx1 < 0) ? pc.cval : load_f32(In0, uint(sy0) * W + uint(sx1));
    float v10 = (sy1 < 0 || sx0 < 0) ? pc.cval : load_f32(In0, uint(sy1) * W + uint(sx0));
    float v11 = (sy1 < 0 || sx1 < 0) ? pc.cval : load_f32(In0, uint(sy1) * W + uint(sx1));

    float top = v00 * (1.0f - tx) + v01 * tx;
    float bot = v10 * (1.0f - tx) + v11 * tx;
    store_f32(Out, i, top * (1.0f - ty) + bot * ty);
}
