// fft/fft_f64_real.slang — Capability-gated float64 <-> complex128 conversion & pad/crop helpers.
// Strict pahoehoe binding ABI: set 0, bindings 0..2 + 16-byte push constants.

[[vk::binding(0, 0)]] StructuredBuffer<double> InReal;
[[vk::binding(1, 0)]] StructuredBuffer<double2> InCplx;
[[vk::binding(2, 0)]] RWStructuredBuffer<double2> OutCplx;
[[vk::binding(3, 0)]] RWStructuredBuffer<double> OutReal;

struct RealPC64 {
    uint p0;
    uint p1;
    uint p2;
    uint p3;
};

[[vk::push_constant]]
ConstantBuffer<RealPC64> pc;

[shader("compute")] [numthreads(256, 1, 1)]
void f64_to_c128(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint src_n = pc.p1;
    uint dst_n = pc.p2;
    uint total = batch * dst_n;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / dst_n;
    uint k = idx % dst_n;
    double x = (k < src_n) ? InReal[row * src_n + k] : 0.0;
    OutCplx[idx] = double2(x, 0.0);
}

[shader("compute")] [numthreads(256, 1, 1)]
void c128_to_f64_real(uint3 tid : SV_DispatchThreadID) {
    uint total = pc.p0;
    uint idx = tid.x;
    if (idx >= total) return;
    OutReal[idx] = InCplx[idx].x;
}

[shader("compute")] [numthreads(256, 1, 1)]
void c128_to_f64_imag(uint3 tid : SV_DispatchThreadID) {
    uint total = pc.p0;
    uint idx = tid.x;
    if (idx >= total) return;
    OutReal[idx] = InCplx[idx].y;
}

[shader("compute")] [numthreads(256, 1, 1)]
void f64_pad_crop(uint3 tid : SV_DispatchThreadID) {
    uint batch = pc.p0;
    uint src_n = pc.p1;
    uint dst_n = pc.p2;
    uint total = batch * dst_n;
    uint idx = tid.x;
    if (idx >= total) return;

    uint row = idx / dst_n;
    uint k = idx % dst_n;
    OutReal[idx] = (k < src_n) ? InReal[row * src_n + k] : 0.0;
}

[shader("compute")] [numthreads(256, 1, 1)]
void f64_copy(uint3 tid : SV_DispatchThreadID) {
    uint total = pc.p0;
    uint idx = tid.x;
    if (idx >= total) return;
    OutReal[idx] = InReal[idx];
}
