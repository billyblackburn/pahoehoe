// array/index.slang — Gather, scatter, compaction, unravel & atomic scatter-add
// for 32-bit raw slots (float32 / int32 / bool). Zero shaderFloat64/shaderInt64 required.
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 48-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer In0;
[[vk::binding(1, 0)]] ByteAddressBuffer In1;
[[vk::binding(2, 0)]] ByteAddressBuffer In2;
[[vk::binding(3, 0)]] RWByteAddressBuffer Out;

struct IndexPC {
    uint n;         // total output (or input/work) items
    uint outer;     // outer dim size
    uint src_axis;  // source axis size (or dst_axis for scatter_add/put)
    uint inner;     // inner dim size
    uint idx_axis;  // index / output axis size (or val_n / ndim)
    uint mode;      // 0=wrap (or already validated raise), 1=clip
    uint out_k;     // compacted count k (for unravel)
    uint pad;
    uint4 shape;    // up to 4D shape for nonzero / argwhere unravel
};

[[vk::push_constant]]
ConstantBuffer<IndexPC> pc;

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

void store_u32(RWByteAddressBuffer b, uint idx, uint v) {
    b.Store(idx * 4u, v);
}

void atomic_add_f32(RWByteAddressBuffer b, uint elem_idx, float val) {
    uint byte_off = elem_idx * 4u;
    uint expected = b.Load(byte_off);
    while (true) {
        uint desired = asuint(asfloat(expected) + val);
        uint orig;
        b.InterlockedCompareExchange(byte_off, expected, desired, orig);
        if (orig == expected) break;
        expected = orig;
    }
}

void atomic_add_i32(RWByteAddressBuffer b, uint elem_idx, int val) {
    int orig;
    b.InterlockedAdd(elem_idx * 4u, val, orig);
}

// Flat gather: Out[i] = In0[norm_idx(In1[i], src_axis, mode)]
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void take_flat_32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    int s = norm_idx(asint(load_u32(In1, i)), pc.src_axis, pc.mode);
    store_u32(Out, i, load_u32(In0, uint(s)));
}

// Axis gather (np.take / embedding lookup): Out[o, j, k] = In0[o, norm_idx(In1[j]), k]
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void take_axis_32(uint3 tid : SV_DispatchThreadID) {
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
    store_u32(Out, i, load_u32(In0, src_i));
}

// Along-axis gather (np.take_along_axis): Out[o, j, k] = In0[o, norm_idx(In1[o, j, k]), k]
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void take_along_axis_32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint inner = pc.inner;
    uint idx_axis = pc.idx_axis;
    uint k = i % inner;
    uint tmp = i / inner;
    uint o = tmp / idx_axis;
    int s = norm_idx(asint(load_u32(In1, i)), pc.src_axis, pc.mode);
    uint src_i = (o * pc.src_axis + uint(s)) * inner + k;
    store_u32(Out, i, load_u32(In0, src_i));
}

// Flat scatter (np.put): Out[norm_idx(In0[i], src_axis, mode)] = In1[i % idx_axis]
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void put_flat_32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    int d = norm_idx(asint(load_u32(In0, i)), pc.src_axis, pc.mode);
    uint v = load_u32(In1, i % pc.idx_axis);
    store_u32(Out, uint(d), v);
}

// Along-axis scatter (np.put_along_axis): Out[o, norm_idx(In0[o, j, k]), k] = In1[o, j, k]
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void put_along_axis_32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint inner = pc.inner;
    uint idx_axis = pc.idx_axis;
    uint k = i % inner;
    uint tmp = i / inner;
    uint o = tmp / idx_axis;
    int d = norm_idx(asint(load_u32(In0, i)), pc.src_axis, pc.mode);
    uint dst_i = (o * pc.src_axis + uint(d)) * inner + k;
    store_u32(Out, dst_i, load_u32(In1, i));
}

// Flat atomic scatter-add (float32): Out[norm_idx(In0[i])] += In1[i % idx_axis]
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void scatter_add_flat_f32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    int d = norm_idx(asint(load_u32(In0, i)), pc.src_axis, pc.mode);
    float v = asfloat(load_u32(In1, i % pc.idx_axis));
    atomic_add_f32(Out, uint(d), v);
}

// Flat atomic scatter-add (int32): Out[norm_idx(In0[i])] += In1[i % idx_axis]
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void scatter_add_flat_i32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    int d = norm_idx(asint(load_u32(In0, i)), pc.src_axis, pc.mode);
    int v = asint(load_u32(In1, i % pc.idx_axis));
    atomic_add_i32(Out, uint(d), v);
}

// Axis atomic scatter-add (float32): Out[o, norm_idx(In0[j]), k] += In1[o, j, k]
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void scatter_add_axis_f32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint inner = pc.inner;
    uint idx_axis = pc.idx_axis;
    uint k = i % inner;
    uint tmp = i / inner;
    uint j = tmp % idx_axis;
    uint o = tmp / idx_axis;
    int d = norm_idx(asint(load_u32(In0, j)), pc.src_axis, pc.mode);
    uint dst_i = (o * pc.src_axis + uint(d)) * inner + k;
    atomic_add_f32(Out, dst_i, asfloat(load_u32(In1, i)));
}

// Axis atomic scatter-add (int32): Out[o, norm_idx(In0[j]), k] += In1[o, j, k]
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void scatter_add_axis_i32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    uint inner = pc.inner;
    uint idx_axis = pc.idx_axis;
    uint k = i % inner;
    uint tmp = i / inner;
    uint j = tmp % idx_axis;
    uint o = tmp / idx_axis;
    int d = norm_idx(asint(load_u32(In0, j)), pc.src_axis, pc.mode);
    uint dst_i = (o * pc.src_axis + uint(d)) * inner + k;
    atomic_add_i32(Out, dst_i, asint(load_u32(In1, i)));
}

// Stream compaction: scatter elements where mask In1[i] != 0 using inclusive int32 prefix In2.
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void compact_scatter_32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (asint(load_u32(In1, i)) != 0) {
        uint pos = asint(load_u32(In2, i)) - 1;
        store_u32(Out, pos, load_u32(In0, i));
    }
}

// Compact 1D indices where mask In0[i] != 0 using inclusive int32 prefix In1.
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void compact_indices_1d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (asint(load_u32(In0, i)) != 0) {
        uint pos = asint(load_u32(In1, i)) - 1;
        store_u32(Out, pos, i);
    }
}

// Axis stream compaction: In0 is (outer, src_axis, inner), In1 is bool mask (src_axis),
// In2 is inclusive int32 prefix (src_axis), Out is (outer, idx_axis, inner).
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void compress_axis_32(uint3 tid : SV_DispatchThreadID) {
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
        store_u32(Out, dst_i, load_u32(In0, i));
    }
}

// Unravel flat int32 indices In0 (length out_k) into row-major coordinates Out[d * out_k + i].
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void unravel_nonzero_4d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint k = pc.out_k;
    if (i >= k) return;
    uint rem = load_u32(In0, i);
    uint ndim = pc.idx_axis;
    uint s[4] = { pc.shape.x, pc.shape.y, pc.shape.z, pc.shape.w };
    for (int d = int(ndim) - 1; d >= 0; --d) {
        uint dim_len = s[d];
        uint coord = rem % dim_len;
        rem /= dim_len;
        store_u32(Out, uint(d) * k + i, coord);
    }
}

// Unravel flat int32 indices In0 (length out_k) into (out_k, ndim) coordinates for argwhere.
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void unravel_argwhere_4d(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    uint k = pc.out_k;
    if (i >= k) return;
    uint rem = load_u32(In0, i);
    uint ndim = pc.idx_axis;
    uint s[4] = { pc.shape.x, pc.shape.y, pc.shape.z, pc.shape.w };
    for (int d = int(ndim) - 1; d >= 0; --d) {
        uint dim_len = s[d];
        uint coord = rem % dim_len;
        rem /= dim_len;
        store_u32(Out, i * ndim + uint(d), coord);
    }
}

// In-place boolean mask write: Out[i] = In1[idx] where mask In0[i] != 0.
// mode=0: compacted 1D values indexed via inclusive int32 prefix In2[i]-1.
// mode=1: broadcast/scalar values indexed via (i % idx_axis).
[shader("compute")]
[numthreads(IDX_WG, 1, 1)]
void masked_scatter_32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (asint(load_u32(In0, i)) != 0) {
        uint v_idx = (pc.mode == 0u) ? (uint(asint(load_u32(In2, i)) - 1) % pc.idx_axis) : (i % pc.idx_axis);
        store_u32(Out, i, load_u32(In1, v_idx));
    }
}
