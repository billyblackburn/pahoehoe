// shaders/arrow/validity.slang
// Arrow LSB-packed 1-bit validity bitmap & Kleene 3-valued boolean logic kernels.
// Each thread processes one 32-bit word (32 elements), zero atomics required.

struct ValidityPush {
    uint n;
    uint num_words;
    uint has_a;
    uint has_b;
};

[[vk::push_constant]] ConstantBuffer<ValidityPush> pc;

uint tail_mask(uint w, uint n) {
    uint base = w * 32u;
    if (base >= n) return 0u;
    uint rem = n - base;
    if (rem >= 32u) return 0xFFFFFFFFu;
    return (1u << rem) - 1u;
}

[[vk::binding(0, 0)]] StructuredBuffer<uint> buf_a;
[[vk::binding(1, 0)]] StructuredBuffer<uint> buf_b;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> buf_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void validity_and(uint3 tid : SV_DispatchThreadID) {
    uint w = tid.x;
    if (w >= pc.num_words) return;
    uint va = (pc.has_a != 0u) ? buf_a[w] : 0xFFFFFFFFu;
    uint vb = (pc.has_b != 0u) ? buf_b[w] : 0xFFFFFFFFu;
    buf_out[w] = (va & vb) & tail_mask(w, pc.n);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void validity_or(uint3 tid : SV_DispatchThreadID) {
    uint w = tid.x;
    if (w >= pc.num_words) return;
    uint va = (pc.has_a != 0u) ? buf_a[w] : 0xFFFFFFFFu;
    uint vb = (pc.has_b != 0u) ? buf_b[w] : 0xFFFFFFFFu;
    buf_out[w] = (va | vb) & tail_mask(w, pc.n);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void is_null_bits(uint3 tid : SV_DispatchThreadID) {
    uint w = tid.x;
    if (w >= pc.num_words) return;
    uint va = (pc.has_a != 0u) ? buf_a[w] : 0xFFFFFFFFu;
    buf_out[w] = (~va) & tail_mask(w, pc.n);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void is_not_null_bits(uint3 tid : SV_DispatchThreadID) {
    uint w = tid.x;
    if (w >= pc.num_words) return;
    uint va = (pc.has_a != 0u) ? buf_a[w] : 0xFFFFFFFFu;
    buf_out[w] = va & tail_mask(w, pc.n);
}

// ---------------------------------------------------------------------------
// Kleene 3-valued boolean logic (Arrow / Polars / DuckDB semantics)
// Bindings: 0=bits_a, 1=val_a, 2=bits_b, 3=val_b, 4=out_bits, 5=out_val
// ---------------------------------------------------------------------------
[[vk::binding(0, 0)]] StructuredBuffer<uint> k_bits_a;
[[vk::binding(1, 0)]] StructuredBuffer<uint> k_val_a;
[[vk::binding(2, 0)]] StructuredBuffer<uint> k_bits_b;
[[vk::binding(3, 0)]] StructuredBuffer<uint> k_val_b;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> k_out_bits;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> k_out_val;

[shader("compute")]
[numthreads(256, 1, 1)]
void kleene_and(uint3 tid : SV_DispatchThreadID) {
    uint w = tid.x;
    if (w >= pc.num_words) return;
    uint mask = tail_mask(w, pc.n);
    uint va = ((pc.has_a != 0u) ? k_val_a[w] : 0xFFFFFFFFu) & mask;
    uint vb = ((pc.has_b != 0u) ? k_val_b[w] : 0xFFFFFFFFu) & mask;
    uint a = k_bits_a[w] & va;
    uint b = k_bits_b[w] & vb;
    uint false_a = va & (~a);
    uint false_b = vb & (~b);
    uint out_v = ((va & vb) | false_a | false_b) & mask;
    uint out_b = (a & b) & mask;
    k_out_bits[w] = out_b;
    k_out_val[w] = out_v;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void kleene_or(uint3 tid : SV_DispatchThreadID) {
    uint w = tid.x;
    if (w >= pc.num_words) return;
    uint mask = tail_mask(w, pc.n);
    uint va = ((pc.has_a != 0u) ? k_val_a[w] : 0xFFFFFFFFu) & mask;
    uint vb = ((pc.has_b != 0u) ? k_val_b[w] : 0xFFFFFFFFu) & mask;
    uint a = k_bits_a[w] & va;
    uint b = k_bits_b[w] & vb;
    uint out_v = ((va & vb) | a | b) & mask;
    uint out_b = (a | b) & mask;
    k_out_bits[w] = out_b;
    k_out_val[w] = out_v;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void kleene_not(uint3 tid : SV_DispatchThreadID) {
    uint w = tid.x;
    if (w >= pc.num_words) return;
    uint mask = tail_mask(w, pc.n);
    uint va = ((pc.has_a != 0u) ? k_val_a[w] : 0xFFFFFFFFu) & mask;
    uint a = k_bits_a[w] & va;
    k_out_bits[w] = (~a) & va;
    k_out_val[w] = va;
}
