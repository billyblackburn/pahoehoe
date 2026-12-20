// array/sort_bitonic.slang — Stable shared-memory bitonic row sort (rows <= 1024)
// with runtime generic specialization over key mapping and payload-carry flag.
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 16-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<uint> KeysIn;
[[vk::binding(1, 0)]] StructuredBuffer<uint> ValsIn;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> KeysOut;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> ValsOut;

struct SortPC {
    uint n;      // row length
    uint rows;   // number of rows (grid.x)
    uint pad0;
    uint pad1;
};

[[vk::push_constant]]
ConstantBuffer<SortPC> pc;

static const uint BITONIC_WG = 256u;
static const uint BITONIC_MAX = 1024u;

interface IKeyMap {
    static uint map(uint raw);
    static uint unmap(uint key);
}

struct KeyF32 : IKeyMap {
    static uint map(uint raw) {
        uint u = raw;
        // Canonicalize NaN to +quiet NaN so all NaNs sort after +inf and compare equal.
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0xFFC00000u;
        // Preserve -0.0 (total-order key) so sort keeps its sign; unique/searchsorted use KeyF32Eq.
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    }
    static uint unmap(uint key) {
        return (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
    }
}

struct KeyF32Eq : IKeyMap {
    static uint map(uint raw) {
        uint u = raw;
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0xFFC00000u;
        if (u == 0x80000000u) u = 0u;
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    }
    static uint unmap(uint key) {
        return (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
    }
}

struct KeyI32 : IKeyMap {
    static uint map(uint raw) { return raw ^ 0x80000000u; }
    static uint unmap(uint key) { return key ^ 0x80000000u; }
}

struct KeyBool : IKeyMap {
    static uint map(uint raw) { return (asint(raw) != 0) ? 1u : 0u; }
    static uint unmap(uint key) { return (key != 0u) ? 1u : 0u; }
}

groupshared uint s_keys[BITONIC_MAX];
groupshared uint s_vals[BITONIC_MAX];

[shader("compute")]
[numthreads(BITONIC_WG, 1, 1)]
void bitonic_rows<TKey : IKeyMap, let CARRY : int>(
    uint3 gid : SV_GroupID,
    uint3 lid : SV_GroupThreadID
) {
    if (pc.n == 0u || pc.n > BITONIC_MAX) return;

    uint P = 1u;
    while (P < pc.n) P <<= 1u;
    uint row_base = gid.x * pc.n;

    for (uint idx = lid.x; idx < P; idx += BITONIC_WG) {
        if (idx < pc.n) {
            uint raw = KeysIn[row_base + idx];
            s_keys[idx] = TKey::map(raw);
            s_vals[idx] = (CARRY != 0) ? idx : 0u;
        } else {
            s_keys[idx] = 0xFFFFFFFFu;
            s_vals[idx] = 0xFFFFFFFFu;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint size = 2u; size <= P; size <<= 1u) {
        for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
            for (uint i = lid.x; i < P; i += BITONIC_WG) {
                uint partner = i ^ stride;
                if (partner > i) {
                    bool ascending = ((i & size) == 0u);
                    uint ka = s_keys[i];
                    uint kb = s_keys[partner];
                    uint va = s_vals[i];
                    uint vb = s_vals[partner];
                    bool gt = (ka > kb) || (CARRY != 0 && ka == kb && va > vb);
                    bool lt = (ka < kb) || (CARRY != 0 && ka == kb && va < vb);
                    bool swap_it = ascending ? gt : lt;
                    if (swap_it) {
                        s_keys[i] = kb;
                        s_keys[partner] = ka;
                        s_vals[i] = vb;
                        s_vals[partner] = va;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    for (uint idx = lid.x; idx < pc.n; idx += BITONIC_WG) {
        KeysOut[row_base + idx] = TKey::unmap(s_keys[idx]);
        if (CARRY != 0) {
            ValsOut[row_base + idx] = s_vals[idx];
        }
    }
}
