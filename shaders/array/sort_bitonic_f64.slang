// array/sort_bitonic_f64.slang — Stable shared-memory float64 bitonic row sort (rows <= 1024)
// with runtime generic specialization over key mapping and payload-carry flag.
// Strict pahoehoe binding ABI: set 0, bindings 0..3 + 16-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<double> KeysIn;
[[vk::binding(1, 0)]] StructuredBuffer<uint> ValsIn;
[[vk::binding(2, 0)]] RWStructuredBuffer<double> KeysOut;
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

interface IKeyMap64 {
    static uint64_t map(double raw);
    static double unmap(uint64_t key);
}

static uint64_t _f64_bits(double x) {
    return bit_cast<uint64_t>(x);
}

static bool _f64_is_nan_bits(uint64_t u) {
    return (u & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL;
}

static uint64_t _f64_order_key(uint64_t u) {
    return (u & 0x8000000000000000ULL) ? ~u : (u ^ 0x8000000000000000ULL);
}

static double _f64_unorder_key(uint64_t key) {
    uint64_t u = (key & 0x8000000000000000ULL)
        ? (key ^ 0x8000000000000000ULL)
        : ~key;
    return bit_cast<double>(u);
}

struct KeyF64 : IKeyMap64 {
    static uint64_t map(double raw) {
        uint64_t u = _f64_bits(raw);
        // Canonicalize NaN to +quiet NaN so all NaNs sort after +inf and compare equal.
        if (_f64_is_nan_bits(u)) return 0xFFF8000000000000ULL;
        // Preserve -0.0 (total-order key) so sort keeps its sign.
        return _f64_order_key(u);
    }
    static double unmap(uint64_t key) {
        return _f64_unorder_key(key);
    }
}

// Equality-preserving float key map (-0.0 == +0.0) for unique / rank / searchsorted.
struct KeyF64Eq : IKeyMap64 {
    static uint64_t map(double raw) {
        uint64_t u = _f64_bits(raw);
        if (_f64_is_nan_bits(u)) return 0xFFF8000000000000ULL;
        if (u == 0x8000000000000000ULL) u = 0ULL;
        return _f64_order_key(u);
    }
    static double unmap(uint64_t key) {
        return _f64_unorder_key(key);
    }
}

groupshared uint64_t s_keys[BITONIC_MAX];
groupshared uint s_vals[BITONIC_MAX];

[shader("compute")]
[numthreads(BITONIC_WG, 1, 1)]
void bitonic_rows<TKey : IKeyMap64, let CARRY : int>(
    uint3 gid : SV_GroupID,
    uint3 lid : SV_GroupThreadID
) {
    if (pc.n == 0u || pc.n > BITONIC_MAX) return;

    uint P = 1u;
    while (P < pc.n) P <<= 1u;
    uint row_base = gid.x * pc.n;

    for (uint idx = lid.x; idx < P; idx += BITONIC_WG) {
        if (idx < pc.n) {
            double raw = KeysIn[row_base + idx];
            s_keys[idx] = TKey::map(raw);
            s_vals[idx] = (CARRY != 0) ? idx : 0u;
        } else {
            s_keys[idx] = 0xFFFFFFFFFFFFFFFFULL;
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
                    uint64_t ka = s_keys[i];
                    uint64_t kb = s_keys[partner];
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
