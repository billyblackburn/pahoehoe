// array/sort_radix.slang — Stable LSD 4-bit radix sort (keys and optional payload)
// over mapped uint32 keys. Multi-pass orchestration (histogram -> block scan -> scatter)
// is driven from Python via Device.cached_specialized_kernel.
// Strict pahoehoe binding ABI: set 0, bindings 0..4 + 16-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<uint> KeysIn;
[[vk::binding(1, 0)]] StructuredBuffer<uint> ValsIn;
[[vk::binding(2, 0)]] StructuredBuffer<uint> PrefixIn;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> KeysOut;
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

interface IKeyMap {
    static uint map(uint raw);
    static uint unmap(uint key);
}

struct KeyF32 : IKeyMap {
    static uint map(uint raw) {
        uint u = raw;
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0xFFC00000u;
        // Preserve -0.0 (total-order key) so sort keeps its sign.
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

groupshared uint s_hist[16];
groupshared uint s_rank[RADIX_WG];
groupshared uint s_keys[RADIX_WG];
groupshared uint s_bin_base[16];
groupshared uint s_cnt[16];
groupshared uint s_wave_cnt[64 * 16]; // per-wave bin counts for wave sizes >= 4

// Pass 1 of each radix pass: per-workgroup 16-bin histogram written into KeysOut
// (Python passes the histogram buffer as binding 3). KeysIn already holds mapped keys.
[shader("compute")]
[numthreads(RADIX_WG, 1, 1)]
void radix_hist(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint row = gid.x / pc.blocks;
    uint block = gid.x % pc.blocks;
    uint start = block * RADIX_WG;
    uint valid = (start < pc.row_len) ? min(RADIX_WG, pc.row_len - start) : 0u;

    if (lid.x < 16u) s_hist[lid.x] = 0u;
    GroupMemoryBarrierWithGroupSync();
    if (lid.x < valid) {
        uint key = KeysIn[row * pc.row_len + start + lid.x];
        uint digit = (key >> pc.shift) & 15u;
        InterlockedAdd(s_hist[digit], 1u);
    }
    GroupMemoryBarrierWithGroupSync();
    if (lid.x < 16u) {
        KeysOut[gid.x * 16u + lid.x] = s_hist[lid.x];
    }
}

// Pass 3 of each radix pass: stable scatter using the scanned block histograms.
[shader("compute")]
[numthreads(RADIX_WG, 1, 1)]
void radix_scatter<TKey : IKeyMap, let CARRY : int>(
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

    // Cache keys in shared memory (coalesced global load).
    if (lid.x < valid) {
        s_keys[lid.x] = KeysIn[row_base + start + lid.x];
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
                uint kd = (s_keys[k] >> pc.shift) & 15u;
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
            uint d = (s_keys[lid.x] >> pc.shift) & 15u;
            local_rank = s_rank[lid.x] + s_wave_cnt[wave_id * 16u + d];
        }
    } else {
        if (lid.x < 16u) s_cnt[lid.x] = 0u;
        GroupMemoryBarrierWithGroupSync();
        if (lid.x == 0u) {
            for (uint k = 0u; k < valid; ++k) {
                uint kd = (s_keys[k] >> pc.shift) & 15u;
                s_rank[k] = s_cnt[kd];
                s_cnt[kd] = s_cnt[kd] + 1u;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (lid.x < valid) local_rank = s_rank[lid.x];
    }

    if (lid.x < valid) {
        uint in_idx = row_base + start + lid.x;
        uint key = s_keys[lid.x];
        uint digit = (key >> pc.shift) & 15u;
        uint before = (block > 0u) ? PrefixIn[(row * pc.blocks + block - 1u) * 16u + digit] : 0u;
        uint pos = s_bin_base[digit] + before + local_rank;
        uint out_idx = row_base + pos;
        KeysOut[out_idx] = (pc.unmap != 0u) ? TKey::unmap(key) : key;
        if (CARRY != 0) {
            ValsOut[out_idx] = ValsIn[in_idx];
        }
    }
}
