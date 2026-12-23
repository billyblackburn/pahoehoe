// array/sort_radix_f64_hist.slang — Per-workgroup 16-bin histogram for float64 radix sort.
// KeysIn holds mapped uint64 keys as double bit patterns; KeysOut stores uint32 counts.
// Strict pahoehoe binding ABI: set 0, bindings 0..4 + 16-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<double> KeysIn;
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

groupshared uint s_hist[16];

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
        uint64_t key = bit_cast<uint64_t>(KeysIn[row * pc.row_len + start + lid.x]);
        uint digit = uint((key >> pc.shift) & uint64_t(15));
        InterlockedAdd(s_hist[digit], 1u);
    }
    GroupMemoryBarrierWithGroupSync();
    if (lid.x < 16u) {
        KeysOut[gid.x * 16u + lid.x] = s_hist[lid.x];
    }
}
