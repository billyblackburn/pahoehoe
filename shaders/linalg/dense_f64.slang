// shaders/linalg/dense_f64.slang — Capability-gated batched dense linear algebra kernels (float64).
// Pure IEEE-754 double ops only (zero 64-bit SPIR-V transcendentals).
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 32-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer In0;
[[vk::binding(1, 0)]] ByteAddressBuffer In1;
// globallycoherent is required on RDNA 4 (GFX12) so cross-wave reads after
// AllMemoryBarrierWithGroupSync() do not hit stale per-CU L0 cache lines.
[[vk::binding(2, 0)]] globallycoherent RWByteAddressBuffer Out0;
[[vk::binding(3, 0)]] globallycoherent RWByteAddressBuffer Out1;

struct DensePC {
    uint B;
    uint M;
    uint N;
    uint K;
    uint flags;
    uint stride0;
    uint stride1;
    uint pad;
};

[[vk::push_constant]]
ConstantBuffer<DensePC> pc;

static double load_f64(ByteAddressBuffer b, uint idx) {
    uint2 u = b.Load2(idx * 8u);
    return bit_cast<double>(uint64_t(u.x) | (uint64_t(u.y) << 32u));
}
static double load_out0_f64(uint idx) {
    uint2 u = Out0.Load2(idx * 8u);
    return bit_cast<double>(uint64_t(u.x) | (uint64_t(u.y) << 32u));
}
static double load_out1_f64(uint idx) {
    uint2 u = Out1.Load2(idx * 8u);
    return bit_cast<double>(uint64_t(u.x) | (uint64_t(u.y) << 32u));
}
static void store_out0_f64(uint idx, double v) {
    uint64_t bits = bit_cast<uint64_t>(v);
    Out0.Store2(idx * 8u, uint2(uint(bits), uint(bits >> 32u)));
}
static void store_out1_f64(uint idx, double v) {
    uint64_t bits = bit_cast<uint64_t>(v);
    Out1.Store2(idx * 8u, uint2(uint(bits), uint(bits >> 32u)));
}
static int load_i32(ByteAddressBuffer b, uint idx) { return asint(b.Load(idx * 4u)); }
static void store_out1_i32(uint idx, int v) { Out1.Store(idx * 4u, asuint(v)); }

// ---------------------------------------------------------------------------
// 1. Triangular solve (float64)
// ---------------------------------------------------------------------------

[shader("compute")] [numthreads(64, 1, 1)]
void trsm_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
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
            double acc = load_f64(In1, b_base + i * N + col);
            for (uint j = 0u; j < i; ++j) {
                double a_ij = trans ? load_f64(In0, a_base + j * M + i) : load_f64(In0, a_base + i * M + j);
                acc -= a_ij * load_out0_f64(b_base + j * N + col);
            }
            if (!unit_diag) {
                acc /= load_f64(In0, a_base + i * M + i);
            }
            store_out0_f64(b_base + i * N + col, acc);
        }
    } else {
        for (int ii = int(M) - 1; ii >= 0; --ii) {
            uint i = uint(ii);
            double acc = load_f64(In1, b_base + i * N + col);
            for (uint j = i + 1u; j < M; ++j) {
                double a_ij = trans ? load_f64(In0, a_base + j * M + i) : load_f64(In0, a_base + i * M + j);
                acc -= a_ij * load_out0_f64(b_base + j * N + col);
            }
            if (!unit_diag) {
                acc /= load_f64(In0, a_base + i * M + i);
            }
            store_out0_f64(b_base + i * N + col, acc);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Cholesky panel factorization (float64)
// ---------------------------------------------------------------------------

groupshared double s_chol_diag64;
groupshared int s_chol_err64;

[shader("compute")] [numthreads(64, 1, 1)]
void chol_panel_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint b = gid.x;
    uint M = pc.M;
    uint stride = (pc.stride0 != 0u) ? pc.stride0 : M;
    uint off = pc.K;
    uint base = b * stride * stride + off * stride + off;

    if (lid.x == 0u) {
        s_chol_err64 = 0;
        s_chol_diag64 = 1.0lf;
    }
    AllMemoryBarrierWithGroupSync();

    for (uint k = 0u; k < M; ++k) {
        if (lid.x == 0u) {
            double d = load_out0_f64(base + k * stride + k);
            if (isnan(d) || d <= 0.0lf) {
                s_chol_err64 = int(off + k + 1u);
                s_chol_diag64 = 0.0lf;
            } else {
                double r = sqrt(d);
                store_out0_f64(base + k * stride + k, r);
                s_chol_diag64 = r;
            }
        }
        AllMemoryBarrierWithGroupSync();
        if (s_chol_err64 != 0) break;

        double diag = s_chol_diag64;
        for (uint i = k + 1u + lid.x; i < M; i += 64u) {
            uint p = base + i * stride + k;
            store_out0_f64(p, load_out0_f64(p) / diag);
        }
        AllMemoryBarrierWithGroupSync();

        for (uint j = k + 1u; j < M; ++j) {
            double l_jk = load_out0_f64(base + j * stride + k);
            for (uint i = j + lid.x; i < M; i += 64u) {
                double l_ik = load_out0_f64(base + i * stride + k);
                uint p = base + i * stride + j;
                store_out0_f64(p, load_out0_f64(p) - l_ik * l_jk);
            }
        }
        AllMemoryBarrierWithGroupSync();
    }

    if (lid.x == 0u) {
        store_out1_i32(b, s_chol_err64);
    }
}

// ---------------------------------------------------------------------------
// 3. Partial-pivoting LU panel factorization (float64)
// ---------------------------------------------------------------------------

groupshared double s_piv_val64[64];
groupshared uint s_piv_idx64[64];
groupshared uint s_piv_row64;
groupshared double s_piv_den64;

[shader("compute")] [numthreads(64, 1, 1)]
void lu_panel_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint b = gid.x;
    uint M = pc.M;
    uint N = pc.N;
    uint k0 = pc.K;
    uint stride = (pc.stride0 != 0u) ? pc.stride0 : N;
    uint base = b * stride * stride + k0 * stride + k0;
    uint piv_base = b * stride + k0;

    for (uint j = 0u; j < N; ++j) {
        double best_a = -1.0lf;
        uint best_r = j;
        for (uint r = j + lid.x; r < M; r += 64u) {
            double v = abs(load_out0_f64(base + r * stride + j));
            if (v > best_a || (v == best_a && r < best_r)) {
                best_a = v;
                best_r = r;
            }
        }
        s_piv_val64[lid.x] = best_a;
        s_piv_idx64[lid.x] = best_r;
        AllMemoryBarrierWithGroupSync();

        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (lid.x < s) {
                double ov = s_piv_val64[lid.x + s];
                uint oi = s_piv_idx64[lid.x + s];
                double cv = s_piv_val64[lid.x];
                uint ci = s_piv_idx64[lid.x];
                if (ov > cv || (ov == cv && oi < ci)) {
                    s_piv_val64[lid.x] = ov;
                    s_piv_idx64[lid.x] = oi;
                }
            }
            AllMemoryBarrierWithGroupSync();
        }

        if (lid.x == 0u) {
            uint p = s_piv_idx64[0];
            s_piv_row64 = p;
            s_piv_den64 = load_out0_f64(base + p * stride + j);
            store_out1_i32(piv_base + j, int(k0 + p));
        }
        AllMemoryBarrierWithGroupSync();

        uint pr = s_piv_row64;
        if (pr != j) {
            for (uint c = lid.x; c < N; c += 64u) {
                uint p1 = base + j * stride + c;
                uint p2 = base + pr * stride + c;
                double t = load_out0_f64(p1);
                store_out0_f64(p1, load_out0_f64(p2));
                store_out0_f64(p2, t);
            }
            AllMemoryBarrierWithGroupSync();
        }

        double den = s_piv_den64;
        if (den != 0.0lf) {
            for (uint r = j + 1u + lid.x; r < M; r += 64u) {
                uint p = base + r * stride + j;
                store_out0_f64(p, load_out0_f64(p) / den);
            }
            AllMemoryBarrierWithGroupSync();

            uint rem_r = M - (j + 1u);
            uint rem_c = N - (j + 1u);
            uint total_upd = rem_r * rem_c;
            for (uint u = lid.x; u < total_upd; u += 64u) {
                uint r = j + 1u + (u / rem_c);
                uint c = j + 1u + (u % rem_c);
                double l_rj = load_out0_f64(base + r * stride + j);
                double u_jc = load_out0_f64(base + j * stride + c);
                uint p = base + r * stride + c;
                store_out0_f64(p, load_out0_f64(p) - l_rj * u_jc);
            }
            AllMemoryBarrierWithGroupSync();
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Apply sequential row pivots (float64)
// ---------------------------------------------------------------------------

[shader("compute")] [numthreads(64, 1, 1)]
void apply_pivots_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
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
            double t = load_out0_f64(p1);
            store_out0_f64(p1, load_out0_f64(p2));
            store_out0_f64(p2, t);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Householder QR factorization & Q reconstruction (float64)
// ---------------------------------------------------------------------------

groupshared double s_qr_red64[256];
groupshared double s_qr_tau64;
groupshared double s_qr_scale64;

[shader("compute")] [numthreads(256, 1, 1)]
void qr_householder_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint b = gid.x;
    uint M = pc.M;
    uint N = pc.N;
    uint K = min(M, N);
    uint base = b * M * N;
    uint t_base = b * K;

    for (uint k = 0u; k < K; ++k) {
        double acc = 0.0lf;
        for (uint i = k + lid.x; i < M; i += 256u) {
            double v = load_out0_f64(base + i * N + k);
            acc = fma(v, v, acc);
        }
        s_qr_red64[lid.x] = acc;
        AllMemoryBarrierWithGroupSync();

        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (lid.x < s) s_qr_red64[lid.x] += s_qr_red64[lid.x + s];
            AllMemoryBarrierWithGroupSync();
        }

        if (lid.x == 0u) {
            double norm2 = s_qr_red64[0];
            double x0 = load_out0_f64(base + k * N + k);
            double tail_sq = max(norm2 - x0 * x0, 0.0lf);
            if (tail_sq == 0.0lf || k + 1u >= M) {
                s_qr_tau64 = 0.0lf;
                s_qr_scale64 = 0.0lf;
            } else {
                double nrm = sqrt(norm2);
                double alpha = (x0 >= 0.0lf) ? -nrm : nrm;
                double v0 = x0 - alpha;
                store_out0_f64(base + k * N + k, alpha);
                s_qr_scale64 = 1.0lf / v0;
                double v_norm2 = v0 * v0 + tail_sq;
                s_qr_tau64 = (v_norm2 > 0.0lf) ? (2.0lf * v0 * v0 / v_norm2) : 0.0lf;
            }
            store_out1_f64(t_base + k, s_qr_tau64);
        }
        AllMemoryBarrierWithGroupSync();

        double tau = s_qr_tau64;
        if (tau != 0.0lf) {
            double sc = s_qr_scale64;
            for (uint i = k + 1u + lid.x; i < M; i += 256u) {
                uint p = base + i * N + k;
                store_out0_f64(p, load_out0_f64(p) * sc);
            }
            AllMemoryBarrierWithGroupSync();

            for (uint j = k + 1u + lid.x; j < N; j += 256u) {
                double dot = load_out0_f64(base + k * N + j);
                for (uint i = k + 1u; i < M; ++i) {
                    dot = fma(load_out0_f64(base + i * N + k), load_out0_f64(base + i * N + j), dot);
                }
                double w = tau * dot;
                store_out0_f64(base + k * N + j, load_out0_f64(base + k * N + j) - w);
                for (uint i = k + 1u; i < M; ++i) {
                    uint p = base + i * N + j;
                    store_out0_f64(p, load_out0_f64(p) - w * load_out0_f64(base + i * N + k));
                }
            }
            AllMemoryBarrierWithGroupSync();
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void qr_build_q_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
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
        store_out0_f64(q_base + idx, (row == col) ? 1.0lf : 0.0lf);
    }
    AllMemoryBarrierWithGroupSync();

    for (int kk = int(K) - 1; kk >= 0; --kk) {
        uint k = uint(kk);
        double tau = load_f64(In1, t_base + k);
        if (tau != 0.0lf) {
            for (uint j = k + lid.x; j < Qcols; j += 256u) {
                double dot = load_out0_f64(q_base + k * Qcols + j);
                for (uint i = k + 1u; i < M; ++i) {
                    dot = fma(load_f64(In0, r_base + i * N + k), load_out0_f64(q_base + i * Qcols + j), dot);
                }
                double w = tau * dot;
                store_out0_f64(q_base + k * Qcols + j, load_out0_f64(q_base + k * Qcols + j) - w);
                for (uint i = k + 1u; i < M; ++i) {
                    uint p = q_base + i * Qcols + j;
                    store_out0_f64(p, load_out0_f64(p) - w * load_f64(In0, r_base + i * N + k));
                }
            }
            AllMemoryBarrierWithGroupSync();
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Cyclic parallel Jacobi symmetric eigensolver (float64)
// ---------------------------------------------------------------------------

groupshared double s_jac_c64[256];
groupshared double s_jac_s64[256];
groupshared double s_jac_off64;
groupshared double s_jac_diag64;
groupshared uint s_jac_p64[256];
groupshared uint s_jac_q64[256];

static uint circle_slot64(uint s, uint r, uint n_pad) {
    if (s == 0u) return 0u;
    uint modv = n_pad - 1u;
    return ((s - 1u + r) % modv) + 1u;
}

static void jacobi_cs_f64(double app, double aqq, double apq, out double c, out double s) {
    if (apq == 0.0lf) {
        c = 1.0lf;
        s = 0.0lf;
        return;
    }
    double tau = (aqq - app) / (2.0lf * apq);
    double t;
    if (abs(tau) > 1e150lf) {
        t = 0.5lf / tau;
    } else if (tau >= 0.0lf) {
        t = 1.0lf / (tau + sqrt(1.0lf + tau * tau));
    } else {
        t = -1.0lf / (-tau + sqrt(1.0lf + tau * tau));
    }
    c = 1.0lf / sqrt(1.0lf + t * t);
    s = t * c;
}

[shader("compute")] [numthreads(256, 1, 1)]
void eigh_jacobi_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint b = gid.x;
    uint N = pc.M;
    bool compute_v = (pc.flags & 1u) != 0u;
    uint base = b * N * N;

    if (compute_v) {
        uint total = N * N;
        for (uint idx = lid.x; idx < total; idx += 256u) {
            uint r = idx / N;
            uint c = idx % N;
            store_out1_f64(base + idx, (r == c) ? 1.0lf : 0.0lf);
        }
        AllMemoryBarrierWithGroupSync();
    }
    if (N <= 1u) return;

    uint n_pad = (N + 1u) & ~1u;
    uint half = n_pad >> 1u;
    uint max_sweeps = 40u;

    for (uint sweep = 0u; sweep < max_sweeps; ++sweep) {
        double loc_off = 0.0lf;
        double loc_diag = 0.0lf;
        for (uint idx = lid.x; idx < N * N; idx += 256u) {
            uint r = idx / N;
            uint c = idx % N;
            double v = abs(load_out0_f64(base + idx));
            if (r == c) loc_diag = max(loc_diag, v);
            else if (r < c) loc_off = max(loc_off, v);
        }
        s_jac_c64[lid.x] = loc_off;
        s_jac_s64[lid.x] = loc_diag;
        AllMemoryBarrierWithGroupSync();
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (lid.x < s) {
                s_jac_c64[lid.x] = max(s_jac_c64[lid.x], s_jac_c64[lid.x + s]);
                s_jac_s64[lid.x] = max(s_jac_s64[lid.x], s_jac_s64[lid.x + s]);
            }
            AllMemoryBarrierWithGroupSync();
        }
        if (lid.x == 0u) {
            s_jac_off64 = s_jac_c64[0];
            s_jac_diag64 = s_jac_s64[0];
        }
        AllMemoryBarrierWithGroupSync();
        if (s_jac_off64 <= 1e-14lf * max(s_jac_diag64, 1e-300lf) || s_jac_off64 == 0.0lf) break;

        for (uint r = 0u; r < n_pad - 1u; ++r) {
            for (uint k_base = 0u; k_base < half; k_base += 256u) {
                uint chunk = min(256u, half - k_base);
                uint k = k_base + lid.x;
                if (lid.x < chunk) {
                    uint p = circle_slot64(k, r, n_pad);
                    uint q = circle_slot64(n_pad - 1u - k, r, n_pad);
                    if (p > q) { uint tmp = p; p = q; q = tmp; }
                    s_jac_p64[lid.x] = p;
                    s_jac_q64[lid.x] = q;
                    if (q < N) {
                        double app = load_out0_f64(base + p * N + p);
                        double aqq = load_out0_f64(base + q * N + q);
                        double apq = load_out0_f64(base + p * N + q);
                        double cc, ss;
                        if (abs(apq) > 1e-16lf * max(abs(app) + abs(aqq), 1e-300lf)) {
                            jacobi_cs_f64(app, aqq, apq, cc, ss);
                        } else {
                            cc = 1.0lf;
                            ss = 0.0lf;
                        }
                        s_jac_c64[lid.x] = cc;
                        s_jac_s64[lid.x] = ss;
                    } else {
                        s_jac_c64[lid.x] = 1.0lf;
                        s_jac_s64[lid.x] = 0.0lf;
                    }
                }
                AllMemoryBarrierWithGroupSync();

                uint work = chunk * N;
                for (uint w = lid.x; w < work; w += 256u) {
                    uint pl = w / N;
                    uint col = w % N;
                    double ss = s_jac_s64[pl];
                    if (ss != 0.0lf) {
                        double cc = s_jac_c64[pl];
                        uint p = s_jac_p64[pl];
                        uint q = s_jac_q64[pl];
                        uint ip = base + p * N + col;
                        uint iq = base + q * N + col;
                        double ap = load_out0_f64(ip);
                        double aq = load_out0_f64(iq);
                        store_out0_f64(ip, cc * ap - ss * aq);
                        store_out0_f64(iq, ss * ap + cc * aq);
                    }
                }
                AllMemoryBarrierWithGroupSync();

                for (uint w = lid.x; w < work; w += 256u) {
                    uint pl = w / N;
                    uint row = w % N;
                    double ss = s_jac_s64[pl];
                    if (ss != 0.0lf) {
                        double cc = s_jac_c64[pl];
                        uint p = s_jac_p64[pl];
                        uint q = s_jac_q64[pl];
                        uint ip = base + row * N + p;
                        uint iq = base + row * N + q;
                        double ap = load_out0_f64(ip);
                        double aq = load_out0_f64(iq);
                        store_out0_f64(ip, cc * ap - ss * aq);
                        store_out0_f64(iq, ss * ap + cc * aq);
                    }
                }
                AllMemoryBarrierWithGroupSync();

                if (compute_v) {
                    for (uint w = lid.x; w < work; w += 256u) {
                        uint pl = w / N;
                        uint row = w % N;
                        double ss = s_jac_s64[pl];
                        if (ss != 0.0lf) {
                            double cc = s_jac_c64[pl];
                            uint p = s_jac_p64[pl];
                            uint q = s_jac_q64[pl];
                            uint ip = base + row * N + p;
                            uint iq = base + row * N + q;
                            double vp = load_out1_f64(ip);
                            double vq = load_out1_f64(iq);
                            store_out1_f64(ip, cc * vp - ss * vq);
                            store_out1_f64(iq, ss * vp + cc * vq);
                        }
                    }
                    AllMemoryBarrierWithGroupSync();
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. One-sided Jacobi SVD (float64)
// ---------------------------------------------------------------------------

groupshared uint s_svd_conv64;

[shader("compute")] [numthreads(256, 1, 1)]
void svd_jacobi_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint b = gid.x;
    uint M = pc.M;
    uint N = pc.N;
    uint w_base = b * M * N;
    uint v_base = b * N * N;

    for (uint idx = lid.x; idx < N * N; idx += 256u) {
        uint r = idx / N;
        uint c = idx % N;
        store_out1_f64(v_base + idx, (r == c) ? 1.0lf : 0.0lf);
    }
    AllMemoryBarrierWithGroupSync();
    if (N <= 1u) return;

    uint n_pad = (N + 1u) & ~1u;
    uint half = n_pad >> 1u;
    uint max_sweeps = 50u;

    for (uint sweep = 0u; sweep < max_sweeps; ++sweep) {
        uint loc_dirty = 0u;

        for (uint r = 0u; r < n_pad - 1u; ++r) {
            for (uint k_base = 0u; k_base < half; k_base += 256u) {
                uint chunk = min(256u, half - k_base);
                uint k = k_base + lid.x;
                if (lid.x < chunk) {
                    uint p = circle_slot64(k, r, n_pad);
                    uint q = circle_slot64(n_pad - 1u - k, r, n_pad);
                    if (p > q) { uint tmp = p; p = q; q = tmp; }
                    s_jac_p64[lid.x] = p;
                    s_jac_q64[lid.x] = q;
                    if (q < N) {
                        double app = 0.0lf;
                        double aqq = 0.0lf;
                        double apq = 0.0lf;
                        for (uint i = 0u; i < M; ++i) {
                            double wp = load_out0_f64(w_base + i * N + p);
                            double wq = load_out0_f64(w_base + i * N + q);
                            app = fma(wp, wp, app);
                            aqq = fma(wq, wq, aqq);
                            apq = fma(wp, wq, apq);
                        }
                        double thresh = 1e-14lf * sqrt(app * aqq);
                        double cc, ss;
                        if (abs(apq) > max(thresh, 1e-300lf)) {
                            loc_dirty = 1u;
                            jacobi_cs_f64(app, aqq, apq, cc, ss);
                        } else {
                            cc = 1.0lf;
                            ss = 0.0lf;
                        }
                        s_jac_c64[lid.x] = cc;
                        s_jac_s64[lid.x] = ss;
                    } else {
                        s_jac_c64[lid.x] = 1.0lf;
                        s_jac_s64[lid.x] = 0.0lf;
                    }
                }
                AllMemoryBarrierWithGroupSync();

                uint work_w = chunk * M;
                for (uint w = lid.x; w < work_w; w += 256u) {
                    uint pl = w / M;
                    uint row = w % M;
                    double ss = s_jac_s64[pl];
                    if (ss != 0.0lf) {
                        double cc = s_jac_c64[pl];
                        uint p = s_jac_p64[pl];
                        uint q = s_jac_q64[pl];
                        uint ip = w_base + row * N + p;
                        uint iq = w_base + row * N + q;
                        double wp = load_out0_f64(ip);
                        double wq = load_out0_f64(iq);
                        store_out0_f64(ip, cc * wp - ss * wq);
                        store_out0_f64(iq, ss * wp + cc * wq);
                    }
                }
                AllMemoryBarrierWithGroupSync();

                uint work_v = chunk * N;
                for (uint w = lid.x; w < work_v; w += 256u) {
                    uint pl = w / N;
                    uint row = w % N;
                    double ss = s_jac_s64[pl];
                    if (ss != 0.0lf) {
                        double cc = s_jac_c64[pl];
                        uint p = s_jac_p64[pl];
                        uint q = s_jac_q64[pl];
                        uint ip = v_base + row * N + p;
                        uint iq = v_base + row * N + q;
                        double vp = load_out1_f64(ip);
                        double vq = load_out1_f64(iq);
                        store_out1_f64(ip, cc * vp - ss * vq);
                        store_out1_f64(iq, ss * vp + cc * vq);
                    }
                }
                AllMemoryBarrierWithGroupSync();
            }
        }
        s_jac_p64[lid.x] = loc_dirty;
        AllMemoryBarrierWithGroupSync();
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (lid.x < s) s_jac_p64[lid.x] |= s_jac_p64[lid.x + s];
            AllMemoryBarrierWithGroupSync();
        }
        if (lid.x == 0u) s_svd_conv64 = s_jac_p64[0];
        AllMemoryBarrierWithGroupSync();
        if (s_svd_conv64 == 0u) break;
    }
}

// ---------------------------------------------------------------------------
// 8. Column gather (float64)
// ---------------------------------------------------------------------------

[shader("compute")] [numthreads(256, 1, 1)]
void gather_cols_f64(uint3 tid : SV_DispatchThreadID) {
    uint total = pc.B * pc.M * pc.N;
    uint idx = tid.x;
    if (idx >= total) return;
    uint c = idx % pc.N;
    uint tmp = idx / pc.N;
    uint r = tmp % pc.M;
    uint b = tmp / pc.M;
    uint src_c = uint(load_i32(In1, b * pc.N + c));
    store_out0_f64(idx, load_f64(In0, (b * pc.M + r) * pc.N + src_c));
}
