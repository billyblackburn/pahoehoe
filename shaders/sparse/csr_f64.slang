// shaders/sparse/csr_f64.slang — Capability-gated CSR sparse matrix kernels (float64).
// Pure IEEE-754 double ops only (zero 64-bit SPIR-V transcendentals).
// Strict pahoehoe binding ABI: set 0, bindings 0..6 + 32-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer In0;
[[vk::binding(1, 0)]] ByteAddressBuffer In1;
[[vk::binding(2, 0)]] ByteAddressBuffer In2;
[[vk::binding(3, 0)]] ByteAddressBuffer In3;
[[vk::binding(4, 0)]] RWByteAddressBuffer Out0;
[[vk::binding(5, 0)]] RWByteAddressBuffer Out1;
[[vk::binding(6, 0)]] RWByteAddressBuffer Out2;

struct CsrPC {
    uint nrows;
    uint ncols;
    uint nrhs;
    uint nnz;
    uint flags;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<CsrPC> pc;

static double load_f64(ByteAddressBuffer b, uint idx) {
    uint2 u = b.Load2(idx * 8u);
    return bit_cast<double>(uint64_t(u.x) | (uint64_t(u.y) << 32u));
}
static double load_rw_f64(RWByteAddressBuffer b, uint idx) {
    uint2 u = b.Load2(idx * 8u);
    return bit_cast<double>(uint64_t(u.x) | (uint64_t(u.y) << 32u));
}
static void store_f64(RWByteAddressBuffer b, uint idx, double v) {
    uint64_t bits = bit_cast<uint64_t>(v);
    b.Store2(idx * 8u, uint2(uint(bits), uint(bits >> 32u)));
}
static int load_i32(ByteAddressBuffer b, uint idx) { return asint(b.Load(idx * 4u)); }
static void store_i32(RWByteAddressBuffer b, uint idx, int v) { b.Store(idx * 4u, asuint(v)); }

[shader("compute")] [numthreads(256, 1, 1)]
void csr_spmv_scalar_f64(uint3 tid : SV_DispatchThreadID) {
    uint r = tid.x;
    if (r >= pc.nrows) return;
    uint start = uint(load_i32(In2, r));
    uint end = uint(load_i32(In2, r + 1u));
    double acc = 0.0lf;
    for (uint p = start; p < end; ++p) {
        uint col = uint(load_i32(In1, p));
        acc = fma(load_f64(In0, p), load_f64(In3, col), acc);
    }
    store_f64(Out0, r, acc);
}

groupshared double s_spmv_f64[256];

[shader("compute")] [numthreads(256, 1, 1)]
void csr_spmv_group_f64(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint row_local = lid.x >> 4u;
    uint lane = lid.x & 15u;
    uint r = gid.x * 16u + row_local;

    double acc = 0.0lf;
    if (r < pc.nrows) {
        uint start = uint(load_i32(In2, r));
        uint end = uint(load_i32(In2, r + 1u));
        for (uint p = start + lane; p < end; p += 16u) {
            uint col = uint(load_i32(In1, p));
            acc = fma(load_f64(In0, p), load_f64(In3, col), acc);
        }
    }
    s_spmv_f64[lid.x] = acc;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = 8u; s > 0u; s >>= 1u) {
        if (lane < s) {
            s_spmv_f64[lid.x] += s_spmv_f64[lid.x + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u && r < pc.nrows) {
        store_f64(Out0, r, s_spmv_f64[lid.x]);
    }
}

[shader("compute")] [numthreads(16, 16, 1)]
void csr_spmm_f64(uint3 tid : SV_DispatchThreadID) {
    uint col = tid.x;
    uint row = tid.y;
    if (row >= pc.nrows || col >= pc.nrhs) return;
    uint start = uint(load_i32(In2, row));
    uint end = uint(load_i32(In2, row + 1u));
    double acc = 0.0lf;
    for (uint p = start; p < end; ++p) {
        uint c = uint(load_i32(In1, p));
        acc = fma(load_f64(In0, p), load_f64(In3, c * pc.nrhs + col), acc);
    }
    store_f64(Out0, row * pc.nrhs + col, acc);
}

[shader("compute")] [numthreads(256, 1, 1)]
void csr_transpose_scatter_f64(uint3 tid : SV_DispatchThreadID) {
    uint r = tid.x;
    if (r >= pc.nrows) return;
    uint start = uint(load_i32(In2, r));
    uint end = uint(load_i32(In2, r + 1u));
    for (uint p = start; p < end; ++p) {
        uint col = uint(load_i32(In1, p));
        uint pos;
        Out2.InterlockedAdd(col * 4u, 1u, pos);
        store_i32(Out1, pos, int(r));
        store_f64(Out0, pos, load_f64(In0, p));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void csr_diag_f64(uint3 tid : SV_DispatchThreadID) {
    uint r = tid.x;
    uint diag_len = min(pc.nrows, pc.ncols);
    if (r >= diag_len) return;
    uint start = uint(load_i32(In2, r));
    uint end = uint(load_i32(In2, r + 1u));
    double acc = 0.0lf;
    for (uint p = start; p < end; ++p) {
        if (load_i32(In1, p) == int(r)) {
            acc += load_f64(In0, p);
        }
    }
    store_f64(Out0, r, acc);
}

[shader("compute")] [numthreads(256, 1, 1)]
void csr_to_dense_f64(uint3 tid : SV_DispatchThreadID) {
    uint r = tid.x;
    if (r >= pc.nrows) return;
    uint start = uint(load_i32(In2, r));
    uint end = uint(load_i32(In2, r + 1u));
    uint row_base = r * pc.ncols;
    for (uint p = start; p < end; ++p) {
        uint col = uint(load_i32(In1, p));
        uint dst = row_base + col;
        store_f64(Out0, dst, load_rw_f64(Out0, dst) + load_f64(In0, p));
    }
}
