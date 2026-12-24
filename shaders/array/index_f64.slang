// array/index_f64.slang — Gather, scatter & compaction for 64-bit raw slots (float64 / complex64).
// Uses pure 32-bit uint2 loads/stores (zero shaderFloat64/shaderInt64 required for movement!).
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 48-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer In0;
[[vk::binding(1, 0)]] ByteAddressBuffer In1;
[[vk::binding(2, 0)]] ByteAddressBuffer In2;
[[vk::binding(3, 0)]] RWByteAddressBuffer Out;

struct IndexPC64 {
    uint n;
    uint outer;
    uint src_axis;
    uint inner;
    uint idx_axis;
    uint mode;
    uint out_k;
    uint pad;
    uint4 shape;
};

[[vk::push_constant]]
ConstantBuffer<IndexPC64> pc;

static const uint IDX_WG = 256u;

int norm_idx(int idx, uint axis_len, uint mode) {
    int n = int(axis_len);
    if (mode == 1u) {
        if (idx < 0) return 0;
        if (idx >= n) return n - 1;
        return idx;
    }
    if (idx >= 0) {
        return int(uint(idx) % axis_len);
    }
    uint rem = (0u - uint(idx)) % axis_len;
    return (rem == 0u) ? 0 : int(axis_len - rem);
}

uint load_u32(ByteAddressBuffer b, uint idx) {
    return b.Load(idx * 4u);
}

uint2 load_u64_pair(ByteAddressBuffer b, uint idx) {
    return b.Load2(idx * 8u);
}

void store_u64_pair(RWByteAddressBuffer b, uint idx, uint2 v) {
    b.Store2(idx * 8u, v);
}

[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void take_flat_64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    int s = norm_idx(asint(load_u32(In1, i)), pc.src_axis, pc.mode);
    store_u64_pair(Out, i, load_u64_pair(In0, uint(s)));
}

[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void take_axis_64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint inner = pc.inner;
    uint idx_axis = pc.idx_axis;
    uint k = i % inner;
    uint tmp = i / inner;
    uint j = tmp % idx_axis;
    uint o = tmp / idx_axis;
    int s = norm_idx(asint(load_u32(In1, j)), pc.src_axis, pc.mode);
    uint src_i = (o * pc.src_axis + uint(s)) * inner + k;
    store_u64_pair(Out, i, load_u64_pair(In0, src_i));
}

[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void take_along_axis_64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint inner = pc.inner;
    uint idx_axis = pc.idx_axis;
    uint k = i % inner;
    uint tmp = i / inner;
    uint o = tmp / idx_axis;
    int s = norm_idx(asint(load_u32(In1, i)), pc.src_axis, pc.mode);
    uint src_i = (o * pc.src_axis + uint(s)) * inner + k;
    store_u64_pair(Out, i, load_u64_pair(In0, src_i));
}

[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void put_flat_64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    int d = norm_idx(asint(load_u32(In0, i)), pc.src_axis, pc.mode);
    store_u64_pair(Out, uint(d), load_u64_pair(In1, i % pc.idx_axis));
}

[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void put_along_axis_64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint inner = pc.inner;
    uint idx_axis = pc.idx_axis;
    uint k = i % inner;
    uint tmp = i / inner;
    uint o = tmp / idx_axis;
    int d = norm_idx(asint(load_u32(In0, i)), pc.src_axis, pc.mode);
    uint dst_i = (o * pc.src_axis + uint(d)) * inner + k;
    store_u64_pair(Out, dst_i, load_u64_pair(In1, i));
}

[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void compact_scatter_64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (asint(load_u32(In1, i)) != 0) {
        uint pos = asint(load_u32(In2, i)) - 1;
        store_u64_pair(Out, pos, load_u64_pair(In0, i));
    }
}

// Axis stream compaction: In0 is (outer, src_axis, inner), In1 is bool mask (src_axis),
// In2 is inclusive int32 prefix (src_axis), Out is (outer, idx_axis, inner).
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void compress_axis_64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint inner = pc.inner;
    uint src_axis = pc.src_axis;
    uint k = i % inner;
    uint tmp = i / inner;
    uint j = tmp % src_axis;
    uint o = tmp / src_axis;
    if (asint(load_u32(In1, j)) != 0) {
        uint out_j = asint(load_u32(In2, j)) - 1;
        uint dst_i = (o * pc.idx_axis + out_j) * inner + k;
        store_u64_pair(Out, dst_i, load_u64_pair(In0, i));
    }
}

// In-place boolean mask write for 64-bit slots.
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void masked_scatter_64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (asint(load_u32(In0, i)) != 0) {
        uint v_idx = (pc.mode == 0u) ? (uint(asint(load_u32(In2, i)) - 1) % pc.idx_axis) : (i % pc.idx_axis);
        store_u64_pair(Out, i, load_u64_pair(In1, v_idx));
    }
}
