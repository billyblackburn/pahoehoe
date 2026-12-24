// shaders/sparse/csr.slang — CSR sparse matrix kernels (float32 + shared int32 count).
// Strict pahoehoe binding ABI: set 0, bindings 0..6 (In0..In3 read-only, Out0..Out2 RW)
// + 32-byte push constants.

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

static float load_f32(ByteAddressBuffer b, uint idx) { return asfloat(b.Load(idx * 4u)); }
static float load_rw_f32(RWByteAddressBuffer b, uint idx) { return asfloat(b.Load(idx * 4u)); }
static void store_f32(RWByteAddressBuffer b, uint idx, float v) { b.Store(idx * 4u, asuint(v)); }
static int load_i32(ByteAddressBuffer b, uint idx) { return asint(b.Load(idx * 4u)); }
static void store_i32(RWByteAddressBuffer b, uint idx, int v) { b.Store(idx * 4u, asuint(v)); }

// In0=data, In1=indices, In2=indptr, In3=x, Out0=y
[shader("compute")] [numthreads(256, 1, 1)]
void csr_spmv_scalar_f32(uint3 tid : SV_DispatchThreadID) {
    uint r = tid.x;
    if (r >= pc.nrows) return;
    uint start = uint(load_i32(In2, r));
    uint end = uint(load_i32(In2, r + 1u));
    float acc = 0.0f;
    for (uint p = start; p < end; ++p) {
        uint col = uint(load_i32(In1, p));
        acc = fma(load_f32(In0, p), load_f32(In3, col), acc);
    }
    store_f32(Out0, r, acc);
}

// Wave-size portable vector-per-row SpMV: 16 threads per row, 16 rows per 256-thread WG.
// In0=data, In1=indices, In2=indptr, In3=x, Out0=y
groupshared float s_spmv_f32[256];

[shader("compute")] [numthreads(256, 1, 1)]
void csr_spmv_group_f32(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint row_local = lid.x >> 4u;
    uint lane = lid.x & 15u;
    uint r = gid.x * 16u + row_local;

    float acc = 0.0f;
    if (r < pc.nrows) {
        uint start = uint(load_i32(In2, r));
        uint end = uint(load_i32(In2, r + 1u));
        for (uint p = start + lane; p < end; p += 16u) {
            uint col = uint(load_i32(In1, p));
            acc = fma(load_f32(In0, p), load_f32(In3, col), acc);
        }
    }
    s_spmv_f32[lid.x] = acc;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = 8u; s > 0u; s >>= 1u) {
        if (lane < s) {
            s_spmv_f32[lid.x] += s_spmv_f32[lid.x + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u && r < pc.nrows) {
        store_f32(Out0, r, s_spmv_f32[lid.x]);
    }
}

// In0=data, In1=indices, In2=indptr, In3=B[ncols, nrhs], Out0=Y[nrows, nrhs]
[shader("compute")] [numthreads(16, 16, 1)]
void csr_spmm_f32(uint3 tid : SV_DispatchThreadID) {
    uint col = tid.x;
    uint row = tid.y;
    if (row >= pc.nrows || col >= pc.nrhs) return;
    uint start = uint(load_i32(In2, row));
    uint end = uint(load_i32(In2, row + 1u));
    float acc = 0.0f;
    for (uint p = start; p < end; ++p) {
        uint c = uint(load_i32(In1, p));
        acc = fma(load_f32(In0, p), load_f32(In3, c * pc.nrhs + col), acc);
    }
    store_f32(Out0, row * pc.nrhs + col, acc);
}

// Shared column-count pass for CSR transpose (In0=indices, Out0=col_counts[ncols]).
[shader("compute")] [numthreads(256, 1, 1)]
void csr_transpose_count(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.nnz) return;
    uint c = uint(load_i32(In0, i));
    Out0.InterlockedAdd(c * 4u, 1u);
}

// In0=data, In1=indices, In2=indptr, Out0=out_data, Out1=out_indices, Out2=cursor[ncols]
[shader("compute")] [numthreads(256, 1, 1)]
void csr_transpose_scatter_f32(uint3 tid : SV_DispatchThreadID) {
    uint r = tid.x;
    if (r >= pc.nrows) return;
    uint start = uint(load_i32(In2, r));
    uint end = uint(load_i32(In2, r + 1u));
    for (uint p = start; p < end; ++p) {
        uint col = uint(load_i32(In1, p));
        uint pos;
        Out2.InterlockedAdd(col * 4u, 1u, pos);
        store_i32(Out1, pos, int(r));
        store_f32(Out0, pos, load_f32(In0, p));
    }
}

// In0=data, In1=indices, In2=indptr, Out0=diag[min(nrows, ncols)]
[shader("compute")] [numthreads(256, 1, 1)]
void csr_diag_f32(uint3 tid : SV_DispatchThreadID) {
    uint r = tid.x;
    uint diag_len = min(pc.nrows, pc.ncols);
    if (r >= diag_len) return;
    uint start = uint(load_i32(In2, r));
    uint end = uint(load_i32(In2, r + 1u));
    float acc = 0.0f;
    for (uint p = start; p < end; ++p) {
        if (load_i32(In1, p) == int(r)) {
            acc += load_f32(In0, p);
        }
    }
    store_f32(Out0, r, acc);
}

// In0=data, In1=indices, In2=indptr, Out0=dense[nrows, ncols] (zero-initialized)
[shader("compute")] [numthreads(256, 1, 1)]
void csr_to_dense_f32(uint3 tid : SV_DispatchThreadID) {
    uint r = tid.x;
    if (r >= pc.nrows) return;
    uint start = uint(load_i32(In2, r));
    uint end = uint(load_i32(In2, r + 1u));
    uint row_base = r * pc.ncols;
    for (uint p = start; p < end; ++p) {
        uint col = uint(load_i32(In1, p));
        uint dst = row_base + col;
        store_f32(Out0, dst, load_rw_f32(Out0, dst) + load_f32(In0, p));
    }
}
