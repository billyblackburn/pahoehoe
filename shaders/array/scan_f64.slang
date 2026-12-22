// array/scan_f64.slang — Capability-gated float64 (shaderFloat64) arbitrary-length
// axis/1D prefix scans. Wave-size portable: shared-memory Hillis-Steele thread scan.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 16-byte push constants.
//
// Bindings (roles depend on entry point):
//   scan_tile:            In = source,            Out = tile-local scan, Aux = block totals (write)
//   scan_apply_offset:    In = tile-local scan,   Out = final prefix,    Aux = scanned block totals (read)
//   scan_insert_initial:  In = scanned prefix,    Out = identity + prefix along axis

[[vk::binding(0, 0)]] StructuredBuffer<double> In;
[[vk::binding(1, 0)]] RWStructuredBuffer<double> Out;
[[vk::binding(2, 0)]] RWStructuredBuffer<double> Aux;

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

interface IScanOp64 {
    static double identity();
    static double combine(double a, double b);
}

static double _dbl_from_bits(uint64_t bits) {
    return bit_cast<double>(bits);
}

static double _quiet_nan64() {
    return _dbl_from_bits(uint64_t(0x7FF8000000000000ULL));
}

struct AddF64 : IScanOp64 {
    static double identity() { return 0.0lf; }
    static double combine(double a, double b) { return a + b; }
}

struct MulF64 : IScanOp64 {
    static double identity() { return 1.0lf; }
    static double combine(double a, double b) { return a * b; }
}

struct MaxF64 : IScanOp64 {
    static double identity() { return _dbl_from_bits(uint64_t(0xFFF0000000000000ULL)); }
    static double combine(double a, double b) {
        if (isnan(a) || isnan(b)) return _quiet_nan64();
        return (a > b) ? a : b;
    }
}

struct MinF64 : IScanOp64 {
    static double identity() { return _dbl_from_bits(uint64_t(0x7FF0000000000000ULL)); }
    static double combine(double a, double b) {
        if (isnan(a) || isnan(b)) return _quiet_nan64();
        return (a < b) ? a : b;
    }
}

groupshared double s_scan[SCAN_WG];

// One 256-thread workgroup scans one 1024-element tile (4 elements/thread) of one row.
[shader("compute")]
[numthreads(SCAN_WG, 1, 1)]
void scan_tile<T : IScanOp64>(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint row = gid.x / pc.ntiles;
    uint tile = gid.x % pc.ntiles;
    uint o = row / pc.inner;
    uint i = row % pc.inner;
    uint base = o * pc.length * pc.inner + i;
    uint tpos = tile * SCAN_TILE + lid.x * 4u;

    double v0 = T::identity();
    double v1 = T::identity();
    double v2 = T::identity();
    double v3 = T::identity();
    if (tpos + 0u < pc.length) v0 = In[base + (tpos + 0u) * pc.inner];
    if (tpos + 1u < pc.length) v1 = In[base + (tpos + 1u) * pc.inner];
    if (tpos + 2u < pc.length) v2 = In[base + (tpos + 2u) * pc.inner];
    if (tpos + 3u < pc.length) v3 = In[base + (tpos + 3u) * pc.inner];

    double p0 = v0;
    double p1 = T::combine(p0, v1);
    double p2 = T::combine(p1, v2);
    double p3 = T::combine(p2, v3);
    double thread_total = p3;

    // All 256 threads participate regardless of subgroup/wave size.
    s_scan[lid.x] = thread_total;
    GroupMemoryBarrierWithGroupSync();
    for (uint off = 1u; off < SCAN_WG; off <<= 1u) {
        double v = s_scan[lid.x];
        if (lid.x >= off) v = T::combine(s_scan[lid.x - off], v);
        GroupMemoryBarrierWithGroupSync();
        s_scan[lid.x] = v;
        GroupMemoryBarrierWithGroupSync();
    }

    double offset = (lid.x == 0u) ? T::identity() : s_scan[lid.x - 1u];
    double tile_total = s_scan[SCAN_WG - 1u];
    if (lid.x == 0u) {
        Aux[(o * pc.ntiles + tile) * pc.inner + i] = tile_total;
    }

    if (tpos + 0u < pc.length) Out[base + (tpos + 0u) * pc.inner] = T::combine(offset, p0);
    if (tpos + 1u < pc.length) Out[base + (tpos + 1u) * pc.inner] = T::combine(offset, p1);
    if (tpos + 2u < pc.length) Out[base + (tpos + 2u) * pc.inner] = T::combine(offset, p2);
    if (tpos + 3u < pc.length) Out[base + (tpos + 3u) * pc.inner] = T::combine(offset, p3);
}

// Combine tile-local scans with the inclusive prefix of preceding tile totals.
[shader("compute")]
[numthreads(SCAN_WG, 1, 1)]
void scan_apply_offset<T : IScanOp64>(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint row = gid.x / pc.ntiles;
    uint tile = gid.x % pc.ntiles;
    uint o = row / pc.inner;
    uint i = row % pc.inner;
    uint base = o * pc.length * pc.inner + i;
    uint tpos = tile * SCAN_TILE + lid.x * 4u;

    double offset = T::identity();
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

// Prepend one identity element along the scanned axis (Array API include_initial).
[shader("compute")]
[numthreads(SCAN_WG, 1, 1)]
void scan_insert_initial<T : IScanOp64>(uint3 tid : SV_DispatchThreadID) {
    uint new_len = pc.length + 1u;
    uint total = pc.outer * new_len * pc.inner;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / pc.inner;
    uint pos = row % new_len;
    uint o = row / new_len;
    uint i = idx % pc.inner;
    if (pos == 0u) {
        Out[idx] = T::identity();
    } else {
        Out[idx] = In[o * pc.length * pc.inner + (pos - 1u) * pc.inner + i];
    }
}
