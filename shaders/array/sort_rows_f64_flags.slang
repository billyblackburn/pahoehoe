// array/sort_rows_f64_flags.slang — Float64 row equality flags for unique(axis=...).
// Values holds equality-mapped uint64 keys stored as double bit patterns.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 16-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<double> Values;
[[vk::binding(1, 0)]] StructuredBuffer<uint> RowIds;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> Out;

struct RowPC {
    uint n;
    uint stride;
    uint col;
    uint pad0;
};

[[vk::push_constant]]
ConstantBuffer<RowPC> pc;

static const uint ROW_WG = 256u;

// 1 when row i differs from row i-1 (with row 0 always a group start), else 0.
[shader("compute")]
[numthreads(ROW_WG, 1, 1)]
void row_adjacent_flags_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (i == 0u) {
        Out[i] = 1u;
        return;
    }
    uint r0 = RowIds[i - 1u];
    uint r1 = RowIds[i];
    uint base0 = r0 * pc.stride;
    uint base1 = r1 * pc.stride;
    uint flags = 0u;
    for (uint c = 0u; c < pc.stride; ++c) {
        uint64_t v0 = bit_cast<uint64_t>(Values[base0 + c]);
        uint64_t v1 = bit_cast<uint64_t>(Values[base1 + c]);
        if (v0 != v1) {
            flags = 1u;
            break;
        }
    }
    Out[i] = flags;
}
