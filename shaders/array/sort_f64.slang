// array/sort_f64.slang — Stable LSD 4-bit radix sort helpers over mapped uint64 keys
// (stored as double bits in float64 buffers) with optional uint32 payload indices.
// Multi-pass orchestration (map -> histogram -> block scan -> scatter) is driven from Python.
// Strict pahoehoe binding ABI: set 0, bindings 0..4 + 16-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<double> KeysIn;
[[vk::binding(1, 0)]] StructuredBuffer<uint> ValsIn;
[[vk::binding(2, 0)]] StructuredBuffer<uint> PrefixIn;
[[vk::binding(3, 0)]] RWStructuredBuffer<double> KeysOut;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> ValsOut;

struct RadixPC {
    uint row_len;
    uint blocks;
    uint shift;
    uint unmap;
};

[[vk::push_constant]]
ConstantBuffer<RadixPC> pc;

static const uint RADIX_WG = 256u;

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
        if (_f64_is_nan_bits(u)) return 0xFFF8000000000000ULL;
        return _f64_order_key(u);
    }
    static double unmap(uint64_t key) {
        return _f64_unorder_key(key);
    }
}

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

// Map raw doubles to order-preserving uint64 keys stored as double bit patterns.
// pc.row_len is the total element count for this entry point.
[shader("compute")]
[numthreads(RADIX_WG, 1, 1)]
void map_keys_f64<TKey : IKeyMap64>(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.row_len) {
        KeysOut[i] = bit_cast<double>(TKey::map(KeysIn[i]));
    }
}

groupshared uint s_rank[RADIX_WG];
groupshared uint64_t s_keys[RADIX_WG];
groupshared uint s_bin_base[16];
groupshared uint s_cnt[16];
groupshared uint s_wave_cnt[64 * 16]; // per-wave bin counts for wave sizes >= 4

// Pass 3 of each radix pass: stable scatter using the scanned block histograms.
[shader("compute")]
[numthreads(RADIX_WG, 1, 1)]
void radix_scatter<TKey : IKeyMap64, let CARRY : int>(
    uint3 gid : SV_GroupID,
    uint3 lid : SV_GroupThreadID
) {
    uint row = gid.x / pc.blocks;
    uint block = gid.x % pc.blocks;
    uint start = block * RADIX_WG;
    uint valid = (start < pc.row_len) ? min(RADIX_WG, pc.row_len - start) : 0u;
    uint row_base = row * pc.row_len;

    // Row bin bases = exclusive prefix of total counts across bins.
    // Last block's inclusive prefix is the row's total histogram.
    uint last_block_idx = row * pc.blocks + pc.blocks - 1u;
    if (lid.x < 16u) {
        s_bin_base[lid.x] = PrefixIn[last_block_idx * 16u + lid.x];
    }
    GroupMemoryBarrierWithGroupSync();
    if (lid.x == 0u) {
        uint running = 0u;
        for (uint b = 0u; b < 16u; ++b) {
            uint t = s_bin_base[b];
            s_bin_base[b] = running;
            running += t;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Cache mapped keys in shared memory (coalesced global load).
    if (lid.x < valid) {
        s_keys[lid.x] = bit_cast<uint64_t>(KeysIn[row_base + start + lid.x]);
    }
    GroupMemoryBarrierWithGroupSync();

    // Stable in-block ranks: one lane per wave ranks its contiguous slice of up to
    // wave_size elements, then a 16-thread prefix combines wave counts per digit.
    uint lane = WaveGetLaneIndex();
    uint wave_size = WaveGetLaneCount();
    uint wave_id = lid.x / wave_size;
    uint num_waves = (RADIX_WG + wave_size - 1u) / wave_size;
    uint local_rank = 0u;
    if (num_waves <= 64u) {
        for (uint idx = lid.x; idx < num_waves * 16u; idx += RADIX_WG) {
            s_wave_cnt[idx] = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u) {
            uint wstart = wave_id * wave_size;
            uint wend = min(wstart + wave_size, valid);
            uint base_idx = wave_id * 16u;
            for (uint k = wstart; k < wend; ++k) {
                uint kd = uint((s_keys[k] >> pc.shift) & uint64_t(15));
                uint r = s_wave_cnt[base_idx + kd];
                s_rank[k] = r;
                s_wave_cnt[base_idx + kd] = r + 1u;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (lid.x < 16u) {
            uint bin = lid.x;
            uint running = 0u;
            for (uint w = 0u; w < num_waves; ++w) {
                uint idx = w * 16u + bin;
                uint t = s_wave_cnt[idx];
                s_wave_cnt[idx] = running;
                running += t;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (lid.x < valid) {
            uint d = uint((s_keys[lid.x] >> pc.shift) & uint64_t(15));
            local_rank = s_rank[lid.x] + s_wave_cnt[wave_id * 16u + d];
        }
    } else {
        if (lid.x < 16u) s_cnt[lid.x] = 0u;
        GroupMemoryBarrierWithGroupSync();
        if (lid.x == 0u) {
            for (uint k = 0u; k < valid; ++k) {
                uint kd = uint((s_keys[k] >> pc.shift) & uint64_t(15));
                s_rank[k] = s_cnt[kd];
                s_cnt[kd] = s_cnt[kd] + 1u;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (lid.x < valid) local_rank = s_rank[lid.x];
    }

    if (lid.x < valid) {
        uint in_idx = row_base + start + lid.x;
        uint64_t key = s_keys[lid.x];
        uint digit = uint((key >> pc.shift) & uint64_t(15));
        uint before = (block > 0u) ? PrefixIn[(row * pc.blocks + block - 1u) * 16u + digit] : 0u;
        uint pos = s_bin_base[digit] + before + local_rank;
        uint out_idx = row_base + pos;
        KeysOut[out_idx] = (pc.unmap != 0u)
            ? TKey::unmap(key)
            : bit_cast<double>(key);
        if (CARRY != 0) {
            ValsOut[out_idx] = ValsIn[in_idx];
        }
    }
}
