// shaders/arrow/offsets.slang
// GPU kernels over Arrow offset-based layouts (utf8, large_utf8, binary, list, large_list).
// Reads raw UTF-8/binary bytes via uint32 words (zero 8-bit SSBO extension required).

struct OffsetPush {
    uint n;
    uint has_v;
};

[[vk::push_constant]] ConstantBuffer<OffsetPush> pc;

bool bit_valid(StructuredBuffer<uint> bitmap, uint has_bm, uint i) {
    if (has_bm == 0u) return true;
    return ((bitmap[i >> 5u] >> (i & 31u)) & 1u) != 0u;
}

[[vk::binding(0, 0)]] StructuredBuffer<int> off_i32;
[[vk::binding(1, 0)]] StructuredBuffer<uint> val_bm;
[[vk::binding(2, 0)]] RWStructuredBuffer<int> out_len_i32;

[shader("compute")]
[numthreads(256, 1, 1)]
void offset_lengths_i32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!bit_valid(val_bm, pc.has_v, i)) {
        out_len_i32[i] = 0;
        return;
    }
    out_len_i32[i] = off_i32[i + 1u] - off_i32[i];
}

[[vk::binding(0, 0)]] StructuredBuffer<int64_t> off_i64;
[[vk::binding(2, 0)]] RWStructuredBuffer<int64_t> out_len_i64;

[shader("compute")]
[numthreads(256, 1, 1)]
void offset_lengths_i64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!bit_valid(val_bm, pc.has_v, i)) {
        out_len_i64[i] = int64_t(0);
        return;
    }
    out_len_i64[i] = off_i64[i + 1u] - off_i64[i];
}

// FNV-1a 64-bit hash per string/binary element over (offsets, packed_bytes_u32, validity)
// Bindings: 0=off_i32, 1=raw_bytes_u32, 2=val_bm, 3=out_hash_u64
[[vk::binding(1, 0)]] StructuredBuffer<uint> raw_bytes_u32;
[[vk::binding(2, 0)]] StructuredBuffer<uint> hash_val_bm;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint64_t> out_hash_u64;

[shader("compute")]
[numthreads(256, 1, 1)]
void bytes_hash_fnv1a_i32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!bit_valid(hash_val_bm, pc.has_v, i)) {
        out_hash_u64[i] = uint64_t(0);
        return;
    }
    uint start = uint(off_i32[i]);
    uint end = uint(off_i32[i + 1u]);
    uint64_t h = uint64_t(14695981039346656037ULL);
    uint64_t prime = uint64_t(1099511628211ULL);
    for (uint b = start; b < end; ++b) {
        uint word = raw_bytes_u32[b >> 2u];
        uint byte_val = (word >> ((b & 3u) * 8u)) & 0xFFu;
        h ^= uint64_t(byte_val);
        h *= prime;
    }
    out_hash_u64[i] = h;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bytes_hash_fnv1a_i64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!bit_valid(hash_val_bm, pc.has_v, i)) {
        out_hash_u64[i] = uint64_t(0);
        return;
    }
    uint start = uint(off_i64[i]);
    uint end = uint(off_i64[i + 1u]);
    uint64_t h = uint64_t(14695981039346656037ULL);
    uint64_t prime = uint64_t(1099511628211ULL);
    for (uint b = start; b < end; ++b) {
        uint word = raw_bytes_u32[b >> 2u];
        uint byte_val = (word >> ((b & 3u) * 8u)) & 0xFFu;
        h ^= uint64_t(byte_val);
        h *= prime;
    }
    out_hash_u64[i] = h;
}
