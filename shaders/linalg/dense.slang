// shaders/linalg/dense.slang — Batched dense linear algebra kernels (float32).
// Includes TRSM, Cholesky panel, partial-pivoting LU panel, pivot apply,
// Householder QR, cyclic parallel Jacobi EIGH, one-sided Jacobi SVD, and column gather.
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 32-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer In0;
[[vk::binding(1, 0)]] ByteAddressBuffer In1;
// globallycoherent is required on RDNA 4 (GFX12) so cross-wave reads after
// AllMemoryBarrierWithGroupSync() do not hit stale per-CU L0 cache lines.
[[vk::binding(2, 0)]] globallycoherent RWByteAddressBuffer Out0;
[[vk::binding(3, 0)]] globallycoherent RWByteAddressBuffer Out1;

struct DensePC {
    uint B;       // batch count
    uint M;       // rows
    uint N;       // cols (or NRHS for trsm)
    uint K;       // panel offset / rank / inner dim
    uint flags;   // bitmask (lower/upper, trans, unit_diag, compute_v, k1)
    uint stride0; // matrix row stride
    uint stride1; // secondary offset / col_start
    uint pad;     // tertiary param (e.g. piv_stride)
};

[[vk::push_constant]]
ConstantBuffer<DensePC> pc;

static float load_f32(ByteAddressBuffer b, uint idx) { return asfloat(b.Load(idx * 4u)); }
static float load_out0_f32(uint idx) { return asfloat(Out0.Load(idx * 4u)); }
static float load_out1_f32(uint idx) { return asfloat(Out1.Load(idx * 4u)); }
static void store_out0_f32(uint idx, float v) { Out0.Store(idx * 4u, asuint(v)); }
static void store_out1_f32(uint idx, float v) { Out1.Store(idx * 4u, asuint(v)); }
static int load_i32(ByteAddressBuffer b, uint idx) { return asint(b.Load(idx * 4u)); }
static void store_out1_i32(uint idx, int v) { Out1.Store(idx * 4u, asuint(v)); }

// ---------------------------------------------------------------------------
// 1. Triangular solve: op(A) @ X = B_rhs  (In0=A[B,M,M], In1=B[B,M,N], Out0=X[B,M,N])
//    flags: bit0=lower, bit1=trans, bit2=unit_diag
// ---------------------------------------------------------------------------

[shader("compute")] [numthreads(64, 1, 1)]
void trsm_f32(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint b = gid.y;
    uint col = gid.x * 64u + lid.x;
    uint M = pc.M;
    uint N = pc.N;
    if (b >= pc.B || col >= N) return;

    bool lower = (pc.flags & 1u) != 0u;
    bool trans = (pc.flags & 2u) != 0u;
    bool unit_diag = (pc.flags & 4u) != 0u;
    bool forward = (lower != trans);

    uint a_base = b * M * M;
    uint b_base = b * M * N;

    if (forward) {
        for (uint i = 0u; i < M; ++i) {
            float acc = load_f32(In1, b_base + i * N + col);
            for (uint j = 0u; j < i; ++j) {
                float a_ij = trans ? load_f32(In0, a_base + j * M + i) : load_f32(In0, a_base + i * M + j);
                acc -= a_ij * load_out0_f32(b_base + j * N + col);
            }
            if (!unit_diag) {
                acc /= load_f32(In0, a_base + i * M + i);
            }
            store_out0_f32(b_base + i * N + col, acc);
        }
    } else {
        for (int ii = int(M) - 1; ii >= 0; --ii) {
            uint i = uint(ii);
            float acc = load_f32(In1, b_base + i * N + col);
            for (uint j = i + 1u; j < M; ++j) {
                float a_ij = trans ? load_f32(In0, a_base + j * M + i) : load_f32(In0, a_base + i * M + j);
                acc -= a_ij * load_out0_f32(b_base + j * N + col);
            }
            if (!unit_diag) {
                acc /= load_f32(In0, a_base + i * M + i);
            }
            store_out0_f32(b_base + i * N + col, acc);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Cholesky panel factorization (in-place lower triangle in Out0, info[B] in Out1)
//    pc.M = panel size, pc.K = diagonal offset, pc.stride0 = full matrix stride
// ---------------------------------------------------------------------------

groupshared float s_chol_diag;
groupshared int s_chol_err;

[shader("compute")] [numthreads(64, 1, 1)]
void chol_panel_f32(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint b = gid.x;
    uint M = pc.M;
    uint stride = (pc.stride0 != 0u) ? pc.stride0 : M;
    uint off = pc.K;
    uint base = b * stride * stride + off * stride + off;

    if (lid.x == 0u) {
        s_chol_err = 0;
        s_chol_diag = 1.0f;
    }
    AllMemoryBarrierWithGroupSync();

    for (uint k = 0u; k < M; ++k) {
        if (lid.x == 0u) {
            float d = load_out0_f32(base + k * stride + k);
            if (isnan(d) || d <= 0.0f) {
                s_chol_err = int(off + k + 1u);
                s_chol_diag = 0.0f;
            } else {
                float r = sqrt(d);
                store_out0_f32(base + k * stride + k, r);
                s_chol_diag = r;
            }
        }
        AllMemoryBarrierWithGroupSync();
        if (s_chol_err != 0) break;

        float diag = s_chol_diag;
        for (uint i = k + 1u + lid.x; i < M; i += 64u) {
            uint p = base + i * stride + k;
            store_out0_f32(p, load_out0_f32(p) / diag);
        }
        AllMemoryBarrierWithGroupSync();

        // Trailing lower triangle update: for k < j <= i < M
        for (uint j = k + 1u; j < M; ++j) {
            float l_jk = load_out0_f32(base + j * stride + k);
            for (uint i = j + lid.x; i < M; i += 64u) {
                float l_ik = load_out0_f32(base + i * stride + k);
                uint p = base + i * stride + j;
                store_out0_f32(p, load_out0_f32(p) - l_ik * l_jk);
            }
        }
        AllMemoryBarrierWithGroupSync();
    }

    if (lid.x == 0u) {
        store_out1_i32(b, s_chol_err);
    }
}

// ---------------------------------------------------------------------------
// 3. Partial-pivoting LU panel factorization (Out0 = A, Out1 = piv[B, stride0])
//    pc.M = panel rows, pc.N = panel cols, pc.K = panel offset, pc.stride0 = full N
// ---------------------------------------------------------------------------

groupshared float s_piv_val[64];
groupshared uint s_piv_idx[64];
groupshared uint s_piv_row;
groupshared float s_piv_den;

[shader("compute")] [numthreads(64, 1, 1)]
void lu_panel_f32(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint b = gid.x;
    uint M = pc.M;
    uint N = pc.N;
    uint k0 = pc.K;
    uint stride = (pc.stride0 != 0u) ? pc.stride0 : N;
    uint base = b * stride * stride + k0 * stride + k0;
    uint piv_base = b * stride + k0;

    for (uint j = 0u; j < N; ++j) {
        // Local max-abs search over r in [j, M)
        float best_a = -1.0f;
        uint best_r = j;
        for (uint r = j + lid.x; r < M; r += 64u) {
            float v = abs(load_out0_f32(base + r * stride + j));
            if (v > best_a || (v == best_a && r < best_r)) {
                best_a = v;
                best_r = r;
            }
        }
        s_piv_val[lid.x] = best_a;
        s_piv_idx[lid.x] = best_r;
        AllMemoryBarrierWithGroupSync();

        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (lid.x < s) {
                float ov = s_piv_val[lid.x + s];
                uint oi = s_piv_idx[lid.x + s];
                float cv = s_piv_val[lid.x];
                uint ci = s_piv_idx[lid.x];
                if (ov > cv || (ov == cv && oi < ci)) {
                    s_piv_val[lid.x] = ov;
                    s_piv_idx[lid.x] = oi;
                }
            }
            AllMemoryBarrierWithGroupSync();
        }

        if (lid.x == 0u) {
            uint p = s_piv_idx[0];
            s_piv_row = p;
            s_piv_den = load_out0_f32(base + p * stride + j);
            store_out1_i32(piv_base + j, int(k0 + p));
        }
        AllMemoryBarrierWithGroupSync();

        uint pr = s_piv_row;
        if (pr != j) {
            for (uint c = lid.x; c < N; c += 64u) {
                uint p1 = base + j * stride + c;
                uint p2 = base + pr * stride + c;
                float t = load_out0_f32(p1);
                store_out0_f32(p1, load_out0_f32(p2));
                store_out0_f32(p2, t);
            }
            AllMemoryBarrierWithGroupSync();
        }

        float den = s_piv_den;
        if (den != 0.0f) {
            for (uint r = j + 1u + lid.x; r < M; r += 64u) {
                uint p = base + r * stride + j;
                store_out0_f32(p, load_out0_f32(p) / den);
            }
            AllMemoryBarrierWithGroupSync();

            uint rem_r = M - (j + 1u);
            uint rem_c = N - (j + 1u);
            uint total_upd = rem_r * rem_c;
            for (uint u = lid.x; u < total_upd; u += 64u) {
                uint r = j + 1u + (u / rem_c);
                uint c = j + 1u + (u % rem_c);
                float l_rj = load_out0_f32(base + r * stride + j);
                float u_jc = load_out0_f32(base + j * stride + c);
                uint p = base + r * stride + c;
                store_out0_f32(p, load_out0_f32(p) - l_rj * u_jc);
            }
            AllMemoryBarrierWithGroupSync();
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Apply sequential row pivots piv[b, k0..k1) to Out0[B, rows, stride] cols [col_start, col_start+cols)
//    In0=piv, Out0=A, pc.M=rows, pc.N=cols, pc.K=k0, pc.flags=k1, pc.stride0=stride, pc.stride1=col_start, pc.pad=piv_stride
// ---------------------------------------------------------------------------

[shader("compute")] [numthreads(64, 1, 1)]
void apply_pivots_f32(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint b = gid.y;
    uint col_loc = gid.x * 64u + lid.x;
    if (b >= pc.B || col_loc >= pc.N) return;
    uint c = pc.stride1 + col_loc;
    uint stride = pc.stride0;
    uint a_base = b * pc.M * stride;
    uint p_base = b * pc.pad;
    for (uint k = pc.K; k < pc.flags; ++k) {
        uint pr = uint(load_i32(In0, p_base + k));
        if (pr != k) {
            uint p1 = a_base + k * stride + c;
            uint p2 = a_base + pr * stride + c;
            float t = load_out0_f32(p1);
            store_out0_f32(p1, load_out0_f32(p2));
            store_out0_f32(p2, t);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Householder QR factorization & Q reconstruction
//    qr_householder_f32: Out0=A/R[B,M,N], Out1=tau[B,min(M,N)]
//    qr_build_q_f32:     In0=R[B,M,N], In1=tau[B,K], Out0=Q[B,M,pc.stride0]
// ---------------------------------------------------------------------------

groupshared float s_qr_red[256];
groupshared float s_qr_tau;
groupshared float s_qr_scale;

[shader("compute")] [numthreads(256, 1, 1)]
void qr_householder_f32(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint b = gid.x;
    uint M = pc.M;
    uint N = pc.N;
    uint K = min(M, N);
    uint base = b * M * N;
    uint t_base = b * K;

    for (uint k = 0u; k < K; ++k) {
        float acc = 0.0f;
        for (uint i = k + lid.x; i < M; i += 256u) {
            float v = load_out0_f32(base + i * N + k);
            acc = fma(v, v, acc);
        }
        s_qr_red[lid.x] = acc;
        AllMemoryBarrierWithGroupSync();

        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (lid.x < s) s_qr_red[lid.x] += s_qr_red[lid.x + s];
            AllMemoryBarrierWithGroupSync();
        }

        if (lid.x == 0u) {
            float norm2 = s_qr_red[0];
            float x0 = load_out0_f32(base + k * N + k);
            float tail_sq = max(norm2 - x0 * x0, 0.0f);
            if (tail_sq == 0.0f || k + 1u >= M) {
                s_qr_tau = 0.0f;
                s_qr_scale = 0.0f;
            } else {
                float nrm = sqrt(norm2);
                float alpha = (x0 >= 0.0f) ? -nrm : nrm;
                float v0 = x0 - alpha;
                store_out0_f32(base + k * N + k, alpha);
                s_qr_scale = 1.0f / v0;
                float v_norm2 = v0 * v0 + tail_sq;
                s_qr_tau = (v_norm2 > 0.0f) ? (2.0f * v0 * v0 / v_norm2) : 0.0f;
            }
            store_out1_f32(t_base + k, s_qr_tau);
        }
        AllMemoryBarrierWithGroupSync();

        float tau = s_qr_tau;
        if (tau != 0.0f) {
            float sc = s_qr_scale;
            for (uint i = k + 1u + lid.x; i < M; i += 256u) {
                uint p = base + i * N + k;
                store_out0_f32(p, load_out0_f32(p) * sc);
            }
            AllMemoryBarrierWithGroupSync();

            for (uint j = k + 1u + lid.x; j < N; j += 256u) {
                float dot = load_out0_f32(base + k * N + j);
                for (uint i = k + 1u; i < M; ++i) {
                    dot = fma(load_out0_f32(base + i * N + k), load_out0_f32(base + i * N + j), dot);
                }
                float w = tau * dot;
                store_out0_f32(base + k * N + j, load_out0_f32(base + k * N + j) - w);
                for (uint i = k + 1u; i < M; ++i) {
                    uint p = base + i * N + j;
                    store_out0_f32(p, load_out0_f32(p) - w * load_out0_f32(base + i * N + k));
                }
            }
            AllMemoryBarrierWithGroupSync();
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void qr_build_q_f32(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint b = gid.x;
    uint M = pc.M;
    uint N = pc.N;
    uint K = min(M, N);
    uint Qcols = pc.stride0;
    uint r_base = b * M * N;
    uint t_base = b * K;
    uint q_base = b * M * Qcols;

    uint total = M * Qcols;
    for (uint idx = lid.x; idx < total; idx += 256u) {
        uint row = idx / Qcols;
        uint col = idx % Qcols;
        store_out0_f32(q_base + idx, (row == col) ? 1.0f : 0.0f);
    }
    AllMemoryBarrierWithGroupSync();

    for (int kk = int(K) - 1; kk >= 0; --kk) {
        uint k = uint(kk);
        float tau = load_f32(In1, t_base + k);
        if (tau != 0.0f) {
            for (uint j = k + lid.x; j < Qcols; j += 256u) {
                float dot = load_out0_f32(q_base + k * Qcols + j);
                for (uint i = k + 1u; i < M; ++i) {
                    dot = fma(load_f32(In0, r_base + i * N + k), load_out0_f32(q_base + i * Qcols + j), dot);
                }
                float w = tau * dot;
                store_out0_f32(q_base + k * Qcols + j, load_out0_f32(q_base + k * Qcols + j) - w);
                for (uint i = k + 1u; i < M; ++i) {
                    uint p = q_base + i * Qcols + j;
                    store_out0_f32(p, load_out0_f32(p) - w * load_f32(In0, r_base + i * N + k));
                }
            }
            AllMemoryBarrierWithGroupSync();
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Cyclic parallel Jacobi symmetric eigensolver (eigh_jacobi_f32)
//    Out0 = symmetrized A[B,N,N] (in-place), Out1 = V[B,N,N] (init I_N if flags&1)
// ---------------------------------------------------------------------------

groupshared float s_jac_c[256];
groupshared float s_jac_s[256];
groupshared float s_jac_off;
groupshared float s_jac_diag;
groupshared uint s_jac_p[256];
groupshared uint s_jac_q[256];

static uint circle_slot(uint s, uint r, uint n_pad) {
    if (s == 0u) return 0u;
    uint modv = n_pad - 1u;
    return ((s - 1u + r) % modv) + 1u;
}

static void jacobi_cs_f32(float app, float aqq, float apq, out float c, out float s) {
    if (apq == 0.0f) {
        c = 1.0f;
        s = 0.0f;
        return;
    }
    float tau = (aqq - app) / (2.0f * apq);
    float t;
    if (abs(tau) > 1e18f) {
        t = 0.5f / tau;
    } else if (tau >= 0.0f) {
        t = 1.0f / (tau + sqrt(1.0f + tau * tau));
    } else {
        t = -1.0f / (-tau + sqrt(1.0f + tau * tau));
    }
    c = 1.0f / sqrt(1.0f + t * t);
    s = t * c;
}

[shader("compute")] [numthreads(256, 1, 1)]
void eigh_jacobi_f32(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint b = gid.x;
    uint N = pc.M;
    bool compute_v = (pc.flags & 1u) != 0u;
    uint base = b * N * N;

    if (compute_v) {
        uint total = N * N;
        for (uint idx = lid.x; idx < total; idx += 256u) {
            uint r = idx / N;
            uint c = idx % N;
            store_out1_f32(base + idx, (r == c) ? 1.0f : 0.0f);
        }
        AllMemoryBarrierWithGroupSync();
    }
    if (N <= 1u) return;

    uint n_pad = (N + 1u) & ~1u;
    uint half = n_pad >> 1u;
    uint max_sweeps = 30u;

    for (uint sweep = 0u; sweep < max_sweeps; ++sweep) {
        // Compute max off-diagonal and max diagonal for scale-aware convergence.
        float loc_off = 0.0f;
        float loc_diag = 0.0f;
        for (uint idx = lid.x; idx < N * N; idx += 256u) {
            uint r = idx / N;
            uint c = idx % N;
            float v = abs(load_out0_f32(base + idx));
            if (r == c) loc_diag = max(loc_diag, v);
            else if (r < c) loc_off = max(loc_off, v);
        }
        s_jac_c[lid.x] = loc_off;
        s_jac_s[lid.x] = loc_diag;
        AllMemoryBarrierWithGroupSync();
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (lid.x < s) {
                s_jac_c[lid.x] = max(s_jac_c[lid.x], s_jac_c[lid.x + s]);
                s_jac_s[lid.x] = max(s_jac_s[lid.x], s_jac_s[lid.x + s]);
            }
            AllMemoryBarrierWithGroupSync();
        }
        if (lid.x == 0u) {
            s_jac_off = s_jac_c[0];
            s_jac_diag = s_jac_s[0];
        }
        AllMemoryBarrierWithGroupSync();
        if (s_jac_off <= 1e-6f * max(s_jac_diag, 1e-30f) || s_jac_off == 0.0f) break;

        for (uint r = 0u; r < n_pad - 1u; ++r) {
            for (uint k_base = 0u; k_base < half; k_base += 256u) {
                uint chunk = min(256u, half - k_base);
                uint k = k_base + lid.x;
                if (lid.x < chunk) {
                    uint p = circle_slot(k, r, n_pad);
                    uint q = circle_slot(n_pad - 1u - k, r, n_pad);
                    if (p > q) { uint tmp = p; p = q; q = tmp; }
                    s_jac_p[lid.x] = p;
                    s_jac_q[lid.x] = q;
                    if (q < N) {
                        float app = load_out0_f32(base + p * N + p);
                        float aqq = load_out0_f32(base + q * N + q);
                        float apq = load_out0_f32(base + p * N + q);
                        float cc, ss;
                        if (abs(apq) > 1e-12f * max(abs(app) + abs(aqq), 1e-30f)) {
                            jacobi_cs_f32(app, aqq, apq, cc, ss);
                        } else {
                            cc = 1.0f;
                            ss = 0.0f;
                        }
                        s_jac_c[lid.x] = cc;
                        s_jac_s[lid.x] = ss;
                    } else {
                        s_jac_c[lid.x] = 1.0f;
                        s_jac_s[lid.x] = 0.0f;
                    }
                }
                AllMemoryBarrierWithGroupSync();

                uint work = chunk * N;
                for (uint w = lid.x; w < work; w += 256u) {
                    uint pl = w / N;
                    uint col = w % N;
                    float ss = s_jac_s[pl];
                    if (ss != 0.0f) {
                        float cc = s_jac_c[pl];
                        uint p = s_jac_p[pl];
                        uint q = s_jac_q[pl];
                        uint ip = base + p * N + col;
                        uint iq = base + q * N + col;
                        float ap = load_out0_f32(ip);
                        float aq = load_out0_f32(iq);
                        store_out0_f32(ip, cc * ap - ss * aq);
                        store_out0_f32(iq, ss * ap + cc * aq);
                    }
                }
                AllMemoryBarrierWithGroupSync();

                for (uint w = lid.x; w < work; w += 256u) {
                    uint pl = w / N;
                    uint row = w % N;
                    float ss = s_jac_s[pl];
                    if (ss != 0.0f) {
                        float cc = s_jac_c[pl];
                        uint p = s_jac_p[pl];
                        uint q = s_jac_q[pl];
                        uint ip = base + row * N + p;
                        uint iq = base + row * N + q;
                        float ap = load_out0_f32(ip);
                        float aq = load_out0_f32(iq);
                        store_out0_f32(ip, cc * ap - ss * aq);
                        store_out0_f32(iq, ss * ap + cc * aq);
                    }
                }
                AllMemoryBarrierWithGroupSync();

                if (compute_v) {
                    for (uint w = lid.x; w < work; w += 256u) {
                        uint pl = w / N;
                        uint row = w % N;
                        float ss = s_jac_s[pl];
                        if (ss != 0.0f) {
                            float cc = s_jac_c[pl];
                            uint p = s_jac_p[pl];
                            uint q = s_jac_q[pl];
                            uint ip = base + row * N + p;
                            uint iq = base + row * N + q;
                            float vp = load_out1_f32(ip);
                            float vq = load_out1_f32(iq);
                            store_out1_f32(ip, cc * vp - ss * vq);
                            store_out1_f32(iq, ss * vp + cc * vq);
                        }
                    }
                    AllMemoryBarrierWithGroupSync();
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. One-sided Jacobi SVD (svd_jacobi_f32)
//    Out0 = W[B,M,N] (M >= N, overwritten with U * diag(S)), Out1 = V[B,N,N]
// ---------------------------------------------------------------------------

groupshared uint s_svd_conv;

[shader("compute")] [numthreads(256, 1, 1)]
void svd_jacobi_f32(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint b = gid.x;
    uint M = pc.M;
    uint N = pc.N;
    uint w_base = b * M * N;
    uint v_base = b * N * N;

    for (uint idx = lid.x; idx < N * N; idx += 256u) {
        uint r = idx / N;
        uint c = idx % N;
        store_out1_f32(v_base + idx, (r == c) ? 1.0f : 0.0f);
    }
    AllMemoryBarrierWithGroupSync();
    if (N <= 1u) return;

    uint n_pad = (N + 1u) & ~1u;
    uint half = n_pad >> 1u;
    uint max_sweeps = 40u;

    for (uint sweep = 0u; sweep < max_sweeps; ++sweep) {
        uint loc_dirty = 0u;

        for (uint r = 0u; r < n_pad - 1u; ++r) {
            for (uint k_base = 0u; k_base < half; k_base += 256u) {
                uint chunk = min(256u, half - k_base);
                uint k = k_base + lid.x;
                if (lid.x < chunk) {
                    uint p = circle_slot(k, r, n_pad);
                    uint q = circle_slot(n_pad - 1u - k, r, n_pad);
                    if (p > q) { uint tmp = p; p = q; q = tmp; }
                    s_jac_p[lid.x] = p;
                    s_jac_q[lid.x] = q;
                    if (q < N) {
                        float app = 0.0f;
                        float aqq = 0.0f;
                        float apq = 0.0f;
                        for (uint i = 0u; i < M; ++i) {
                            float wp = load_out0_f32(w_base + i * N + p);
                            float wq = load_out0_f32(w_base + i * N + q);
                            app = fma(wp, wp, app);
                            aqq = fma(wq, wq, aqq);
                            apq = fma(wp, wq, apq);
                        }
                        float thresh = 1e-6f * sqrt(app * aqq);
                        float cc, ss;
                        if (abs(apq) > max(thresh, 1e-30f)) {
                            loc_dirty = 1u;
                            jacobi_cs_f32(app, aqq, apq, cc, ss);
                        } else {
                            cc = 1.0f;
                            ss = 0.0f;
                        }
                        s_jac_c[lid.x] = cc;
                        s_jac_s[lid.x] = ss;
                    } else {
                        s_jac_c[lid.x] = 1.0f;
                        s_jac_s[lid.x] = 0.0f;
                    }
                }
                AllMemoryBarrierWithGroupSync();

                uint work_w = chunk * M;
                for (uint w = lid.x; w < work_w; w += 256u) {
                    uint pl = w / M;
                    uint row = w % M;
                    float ss = s_jac_s[pl];
                    if (ss != 0.0f) {
                        float cc = s_jac_c[pl];
                        uint p = s_jac_p[pl];
                        uint q = s_jac_q[pl];
                        uint ip = w_base + row * N + p;
                        uint iq = w_base + row * N + q;
                        float wp = load_out0_f32(ip);
                        float wq = load_out0_f32(iq);
                        store_out0_f32(ip, cc * wp - ss * wq);
                        store_out0_f32(iq, ss * wp + cc * wq);
                    }
                }
                AllMemoryBarrierWithGroupSync();

                uint work_v = chunk * N;
                for (uint w = lid.x; w < work_v; w += 256u) {
                    uint pl = w / N;
                    uint row = w % N;
                    float ss = s_jac_s[pl];
                    if (ss != 0.0f) {
                        float cc = s_jac_c[pl];
                        uint p = s_jac_p[pl];
                        uint q = s_jac_q[pl];
                        uint ip = v_base + row * N + p;
                        uint iq = v_base + row * N + q;
                        float vp = load_out1_f32(ip);
                        float vq = load_out1_f32(iq);
                        store_out1_f32(ip, cc * vp - ss * vq);
                        store_out1_f32(iq, ss * vp + cc * vq);
                    }
                }
                AllMemoryBarrierWithGroupSync();
            }
        }
        s_jac_p[lid.x] = loc_dirty;
        AllMemoryBarrierWithGroupSync();
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (lid.x < s) s_jac_p[lid.x] |= s_jac_p[lid.x + s];
            AllMemoryBarrierWithGroupSync();
        }
        if (lid.x == 0u) s_svd_conv = s_jac_p[0];
        AllMemoryBarrierWithGroupSync();
        if (s_svd_conv == 0u) break;
    }
}

// ---------------------------------------------------------------------------
// 8. Column gather: Out0[b, r, c] = In0[b, r, In1[b, c]]
// ---------------------------------------------------------------------------

[shader("compute")] [numthreads(256, 1, 1)]
void gather_cols_f32(uint3 tid : SV_DispatchThreadID) {
    uint total = pc.B * pc.M * pc.N;
    uint idx = tid.x;
    if (idx >= total) return;
    uint c = idx % pc.N;
    uint tmp = idx / pc.N;
    uint r = tmp % pc.M;
    uint b = tmp / pc.M;
    uint src_c = uint(load_i32(In1, b * pc.N + c));
    store_out0_f32(idx, load_f32(In0, (b * pc.M + r) * pc.N + src_c));
}
