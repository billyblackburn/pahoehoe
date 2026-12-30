[[vk::binding(0, 0)]] StructuredBuffer<float> x_buf;
[[vk::binding(1, 0)]] StructuredBuffer<float> w_buf;
[[vk::binding(2, 0)]] StructuredBuffer<float> b_buf;
[[vk::binding(3, 0)]] StructuredBuffer<float> dy_buf;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> y_buf;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> dx_buf;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> dw_buf;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> db_buf;

struct Params {
    uint n;
};
[[vk::push_constant]]
ConstantBuffer<Params> pc;

[Differentiable]
float silu_unit(float x, float w, float b) {
    float z = w * x + b;
    return z / (1.0f + exp(-z));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void silu_fwd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    y_buf[i] = silu_unit(x_buf[i], w_buf[i], b_buf[i]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void silu_bwd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    float x = x_buf[i];
    float w = w_buf[i];
    float b = b_buf[i];

    DifferentialPair<float> dx = diffPair(x);
    DifferentialPair<float> dw = diffPair(w);
    DifferentialPair<float> db = diffPair(b);
    bwd_diff(silu_unit)(dx, dw, db, dy_buf[i]);

    dx_buf[i] = dx.d;
    dw_buf[i] = dw.d;
    db_buf[i] = db.d;
}
