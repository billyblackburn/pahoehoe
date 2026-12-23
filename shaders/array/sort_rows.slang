// array/sort_rows.slang — Row-wise helpers for unique(axis=...): gather one column of
// mapped keys along sorted row ids, compare adjacent rows, and gather representative rows.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 16-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<uint> Values;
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

// Out[i] = Values[RowIds[i] * stride + col] for i < pc.n (pc.n = row count).
[shader("compute")]
[numthreads(ROW_WG, 1, 1)]
void gather_row_column(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        Out[i] = Values[RowIds[i] * pc.stride + pc.col];
    }
}

// 1 when row i differs from row i-1 (with row 0 always a group start), else 0.
// Values holds equality-mapped keys so -0/+0 and NaNs compare per the key map.
[shader("compute")]
[numthreads(ROW_WG, 1, 1)]
void row_adjacent_flags(uint3 tid : SV_DispatchThreadID) {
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
        if (Values[base0 + c] != Values[base1 + c]) {
            flags = 1u;
            break;
        }
    }
    Out[i] = flags;
}

// Gather representative rows: Out[g * stride + c] = Values[groupRows[g] * stride + c].
// pc.n is the total output element count (group count * stride).
[shader("compute")]
[numthreads(ROW_WG, 1, 1)]
void gather_unique_rows(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.n) return;
    uint g = idx / pc.stride;
    uint c = idx % pc.stride;
    uint src_row = RowIds[g];
    Out[idx] = Values[src_row * pc.stride + c];
}
