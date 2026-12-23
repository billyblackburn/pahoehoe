// array/sort_rows_f64.slang — Float64 row-wise helpers for unique(axis=...): gather one
// column of mapped keys along sorted row ids and gather representative raw rows.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 16-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<double> Values;
[[vk::binding(1, 0)]] StructuredBuffer<uint> RowIds;
[[vk::binding(2, 0)]] RWStructuredBuffer<double> Out;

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
void gather_row_column_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        Out[i] = Values[RowIds[i] * pc.stride + pc.col];
    }
}

// Gather representative rows: Out[g * stride + c] = Values[groupRows[g] * stride + c].
// pc.n is the total output element count (group count * stride).
[shader("compute")]
[numthreads(ROW_WG, 1, 1)]
void gather_unique_rows_f64(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.n) return;
    uint g = idx / pc.stride;
    uint c = idx % pc.stride;
    uint src_row = RowIds[g];
    Out[idx] = Values[src_row * pc.stride + c];
}
