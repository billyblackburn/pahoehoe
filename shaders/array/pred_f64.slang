// array/pred_f64.slang — Capability-gated float64 predicates returning bool slots (uint32 0/1).
// Strict pahoehoe binding ABI: set 0, bindings 0..1 + 16-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<double> X;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> Y;

struct PredPC64 {
    uint n;
    uint op;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]]
ConstantBuffer<PredPC64> pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void pred_f64(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    double x = X[i];
    uint64_t bits = bit_cast<uint64_t>(x);
    uint64_t mag = bits & 0x7FFFFFFFFFFFFFFFULL;
    uint op = pc.op;
    uint out = 0u;
    if (op == 0u) out = (mag > 0x7FF0000000000000ULL) ? 1u : 0u;       // isnan
    else if (op == 1u) out = (mag == 0x7FF0000000000000ULL) ? 1u : 0u; // isinf
    else if (op == 2u) out = (mag < 0x7FF0000000000000ULL) ? 1u : 0u;  // isfinite
    else if (op == 3u) out = uint(bits >> 63u);                        // signbit
    else if (op == 4u) out = (x == 0.0lf) ? 1u : 0u;                   // logical_not
    Y[i] = out;
}
