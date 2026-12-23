// array/sort_rows_bitonic.slang — Bitonic lexicographic sort of <=1024 row ids using
// equality-mapped uint32 row keys. Stable on duplicate rows via original row-index tie-break.
// Strict pahoehoe binding ABI: set 0, bindings 0..1 + 16-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<uint> Mapped;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> OrderOut;

struct RowSortPC {
    uint rows;
    uint stride;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]]
ConstantBuffer<RowSortPC> pc;

static const uint ROW_SORT_WG = 256u;
static const uint ROW_SORT_MAX = 1024u;
static const uint ROW_SENTINEL = 0xFFFFFFFFu;

groupshared uint s_order[ROW_SORT_MAX];

bool row_less(uint a, uint b) {
    if (a == ROW_SENTINEL) return false;
    if (b == ROW_SENTINEL) return true;
    uint base_a = a * pc.stride;
    uint base_b = b * pc.stride;
    for (uint c = 0u; c < pc.stride; ++c) {
        uint va = Mapped[base_a + c];
        uint vb = Mapped[base_b + c];
        if (va != vb) return va < vb;
    }
    return a < b;
}

[shader("compute")]
[numthreads(ROW_SORT_WG, 1, 1)]
void bitonic_row_ids(uint3 lid : SV_GroupThreadID) {
    if (pc.rows == 0u || pc.rows > ROW_SORT_MAX) return;
    uint P = 1u;
    while (P < pc.rows) P <<= 1u;
    for (uint idx = lid.x; idx < P; idx += ROW_SORT_WG) {
        s_order[idx] = (idx < pc.rows) ? idx : ROW_SENTINEL;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint size = 2u; size <= P; size <<= 1u) {
        for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
            for (uint i = lid.x; i < P; i += ROW_SORT_WG) {
                uint partner = i ^ stride;
                if (partner > i) {
                    bool ascending = ((i & size) == 0u);
                    uint a = s_order[i];
                    uint b = s_order[partner];
                    bool swap_it = ascending ? row_less(b, a) : row_less(a, b);
                    if (swap_it) {
                        s_order[i] = b;
                        s_order[partner] = a;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    for (uint idx = lid.x; idx < pc.rows; idx += ROW_SORT_WG) {
        OrderOut[idx] = s_order[idx];
    }
}
