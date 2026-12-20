// array/scan.slang — Work-efficient arbitrary-length axis/1D prefix scans
// via Slang runtime generic specialization over 32-bit slot ops (f32 / i32 / bool).
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 16-byte push constants.
//
// Bindings (roles depend on entry point):
//   scan_tile:         In = source,          Out = tile-local scan, Aux = block totals (write)
//   scan_apply_offset: In = tile-local scan, Out = final prefix,    Aux = scanned block totals (read)

[[vk::binding(0, 0)]] StructuredBuffer<uint> In;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> Out;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> Aux;

struct ScanPC {
    uint outer;
    uint length;
    uint inner;
    uint ntiles;
};

[[vk::push_constant]]
ConstantBuffer<ScanPC> pc;

static const uint SCAN_WG = 256u;
static const uint SCAN_TILE = 1024u;

interface IScanOp {
    static uint identity();
    static uint combine(uint a, uint b);
}

struct AddF32 : IScanOp {
    static uint identity() { return asuint(0.0f); }
    static uint combine(uint a, uint b) { return asuint(asfloat(a) + asfloat(b)); }
}

struct MulF32 : IScanOp {
    static uint identity() { return asuint(1.0f); }
    static uint combine(uint a, uint b) { return asuint(asfloat(a) * asfloat(b)); }
}

struct MaxF32 : IScanOp {
    static uint identity() { return asuint(asfloat(0xFF800000u)); }
    static uint combine(uint a, uint b) {
        float x = asfloat(a);
        float y = asfloat(b);
        return (isnan(x) || isnan(y)) ? asuint(asfloat(0x7FC00000u)) : asuint(max(x, y));
    }
}

struct MinF32 : IScanOp {
    static uint identity() { return asuint(asfloat(0x7F800000u)); }
    static uint combine(uint a, uint b) {
        float x = asfloat(a);
        float y = asfloat(b);
        return (isnan(x) || isnan(y)) ? asuint(asfloat(0x7FC00000u)) : asuint(min(x, y));
    }
}

struct AddI32 : IScanOp {
    static uint identity() { return 0u; }
    static uint combine(uint a, uint b) { return asuint(asint(a) + asint(b)); }
}

struct MulI32 : IScanOp {
    static uint identity() { return 1u; }
    static uint combine(uint a, uint b) { return asuint(asint(a) * asint(b)); }
}

struct MaxI32 : IScanOp {
    static uint identity() { return 0x80000000u; }
    static uint combine(uint a, uint b) { return asuint(max(asint(a), asint(b))); }
}

struct MinI32 : IScanOp {
    static uint identity() { return 0x7FFFFFFFu; }
    static uint combine(uint a, uint b) { return asuint(min(asint(a), asint(b))); }
}

struct MaxBool : IScanOp {
    static uint identity() { return 0u; }
    static uint combine(uint a, uint b) {
        return ((asint(a) != 0) || (asint(b) != 0)) ? 1u : 0u;
    }
}

struct MinBool : IScanOp {
    static uint identity() { return 1u; }
    static uint combine(uint a, uint b) {
        return ((asint(a) != 0) && (asint(b) != 0)) ? 1u : 0u;
    }
}

groupshared uint s_wave_totals[SCAN_WG];

// Generic wave-level exclusive scan using Hillis-Steele shuffles; all lanes participate.
// Works for any commutative IScanOp and any power-of-two wave size.
uint wave_exclusive_scan<T : IScanOp>(uint v, uint lane, uint wave_size) {
    uint incl = v;
    for (uint off = 1u; off < wave_size; off <<= 1u) {
        uint src = (lane >= off) ? (lane - off) : lane;
        uint other = WaveReadLaneAt(incl, src);
        if (lane >= off) {
            incl = T::combine(other, incl);
        }
    }
    uint prev_src = (lane > 0u) ? (lane - 1u) : 0u;
    uint prev = WaveReadLaneAt(incl, prev_src);
    return (lane > 0u) ? prev : T::identity();
}

// One 256-thread workgroup scans one 1024-element tile (4 elements/thread) of one row.
[shader("compute")]
[numthreads(SCAN_WG, 1, 1)]
void scan_tile<T : IScanOp>(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint row = gid.x / pc.ntiles;
    uint tile = gid.x % pc.ntiles;
    uint o = row / pc.inner;
    uint i = row % pc.inner;
    uint base = o * pc.length * pc.inner + i;
    uint tpos = tile * SCAN_TILE + lid.x * 4u;

    uint v0 = T::identity();
    uint v1 = T::identity();
    uint v2 = T::identity();
    uint v3 = T::identity();
    if (tpos + 0u < pc.length) v0 = In[base + (tpos + 0u) * pc.inner];
    if (tpos + 1u < pc.length) v1 = In[base + (tpos + 1u) * pc.inner];
    if (tpos + 2u < pc.length) v2 = In[base + (tpos + 2u) * pc.inner];
    if (tpos + 3u < pc.length) v3 = In[base + (tpos + 3u) * pc.inner];

    uint p0 = v0;
    uint p1 = T::combine(p0, v1);
    uint p2 = T::combine(p1, v2);
    uint p3 = T::combine(p2, v3);
    uint thread_total = p3;

    uint lane = WaveGetLaneIndex();
    uint wave_size = WaveGetLaneCount();
    uint wave_id = lid.x / wave_size;
    uint num_waves = (SCAN_WG + wave_size - 1u) / wave_size;

    uint wave_excl = wave_exclusive_scan<T>(thread_total, lane, wave_size);
    uint wave_incl = T::combine(wave_excl, thread_total);
    uint wave_total = WaveReadLaneAt(wave_incl, wave_size - 1u);
    if (lane == 0u) s_wave_totals[wave_id] = wave_total;
    GroupMemoryBarrierWithGroupSync();

    if (lid.x == 0u) {
        uint running = T::identity();
        for (uint w = 0u; w < num_waves; ++w) {
            uint t = s_wave_totals[w];
            s_wave_totals[w] = running;
            running = T::combine(running, t);
        }
        Aux[(o * pc.ntiles + tile) * pc.inner + i] = running;
    }
    GroupMemoryBarrierWithGroupSync();

    uint offset = T::combine(s_wave_totals[wave_id], wave_excl);
    if (tpos + 0u < pc.length) Out[base + (tpos + 0u) * pc.inner] = T::combine(offset, p0);
    if (tpos + 1u < pc.length) Out[base + (tpos + 1u) * pc.inner] = T::combine(offset, p1);
    if (tpos + 2u < pc.length) Out[base + (tpos + 2u) * pc.inner] = T::combine(offset, p2);
    if (tpos + 3u < pc.length) Out[base + (tpos + 3u) * pc.inner] = T::combine(offset, p3);
}

// Combine tile-local scans with the inclusive prefix of preceding tile totals.
[shader("compute")]
[numthreads(SCAN_WG, 1, 1)]
void scan_apply_offset<T : IScanOp>(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint row = gid.x / pc.ntiles;
    uint tile = gid.x % pc.ntiles;
    uint o = row / pc.inner;
    uint i = row % pc.inner;
    uint base = o * pc.length * pc.inner + i;
    uint tpos = tile * SCAN_TILE + lid.x * 4u;

    uint offset = T::identity();
    if (tile > 0u) {
        offset = Aux[(o * pc.ntiles + (tile - 1u)) * pc.inner + i];
    }
    for (uint k = 0u; k < 4u; ++k) {
        uint pos = tpos + k;
        if (pos < pc.length) {
            uint p = base + pos * pc.inner;
            Out[p] = T::combine(offset, In[p]);
        }
    }
}
