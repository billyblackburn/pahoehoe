// shaders/arrow/table_f64.slang — Capability-gated float64 segmented min/max for Arrow Table.
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 32-byte push constants.

[[vk::binding(0, 0)]] ByteAddressBuffer In0;
[[vk::binding(1, 0)]] ByteAddressBuffer In1;
[[vk::binding(2, 0)]] ByteAddressBuffer In2;
[[vk::binding(3, 0)]] RWByteAddressBuffer Out;

struct TablePC64 {
    uint n;
    uint num_words;
    uint has_valid;
    uint seed;
    uint col_len;
    uint mode;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]] ConstantBuffer<TablePC64> pc;

uint load_u32(ByteAddressBuffer b, uint idx) { return b.Load(idx * 4u); }
uint2 load_u64_pair(ByteAddressBuffer b, uint idx) { return b.Load2(idx * 8u); }
void store_u64_pair(RWByteAddressBuffer b, uint idx, uint2 v) { b.Store2(idx * 8u, v); }

double load_f64(ByteAddressBuffer b, uint idx) {
    uint2 v = load_u64_pair(b, idx);
    uint64_t u = uint64_t(v.x) | (uint64_t(v.y) << 32u);
    return bit_cast<double>(u);
}

void store_f64(RWByteAddressBuffer b, uint idx, double val) {
    uint64_t u = bit_cast<uint64_t>(val);
    store_u64_pair(b, idx, uint2(uint(u), uint(u >> 32u)));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void seg_minmax_f64(uint3 tid : SV_DispatchThreadID) {
    uint g = tid.x;
    if (g >= pc.n) return;
    uint2 span = load_u64_pair(In2, g);
    uint s = span.x;
    uint e = span.y;
    bool found = false;
    double best = 0.0lf;
    for (uint i = s; i < e; ++i) {
        if (pc.has_valid != 0u && load_u32(In1, i) == 0u) continue;
        double v = load_f64(In0, i);
        if (!found) {
            best = v;
            found = true;
        } else if (pc.mode == 0u) {
            best = (v < best) ? v : best;
        } else {
            best = (v > best) ? v : best;
        }
    }
    store_f64(Out, g, best);
}
