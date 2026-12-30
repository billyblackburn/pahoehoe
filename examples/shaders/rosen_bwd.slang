// One pair of Rosenbrock coordinates per input pair: x = [a0, b0, a1, b1, ...].
[[vk::binding(0, 0)]] StructuredBuffer<float> x;              // packed input coordinates
[[vk::binding(1, 0)]] RWStructuredBuffer<float> loss_terms;   // per-pair loss values
[[vk::binding(2, 0)]] RWStructuredBuffer<float> grad_x;       // d(total loss)/dx, x's layout
struct P { uint n_pairs; };                                   // push constant: pair count
[[vk::push_constant]] ConstantBuffer<P> pc;

// Scalar Rosenbrock function; its minimum is 0 at (a, b) = (1, 1).
// [Differentiable] lets Slang synthesize derivative code for diffPair() / bwd_diff().
[Differentiable]
float rosen_pair(float a, float b) {
    float t1 = 1.0f - a;
    float t2 = b - a * a;
    return t1 * t1 + 10.0f * t2 * t2;
}

// One invocation computes both the primal loss and reverse-mode gradient for one pair.
[shader("compute")] [numthreads(64, 1, 1)]
void rosen_bwd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n_pairs) return;  // tail guard: ignore over-launched threads

    float a = x[2 * i];
    float b = x[2 * i + 1];
    loss_terms[i] = rosen_pair(a, b);  // primal objective value for this pair

    // Wrap pair coordinates as differentiable variables, seed dL/dL = 1.0, and backprop
    // to obtain dL/da and dL/db for the pair.
    var da = diffPair(a);
    var db = diffPair(b);
    bwd_diff(rosen_pair)(da, db, 1.0f);
    grad_x[2 * i] = da.d;
    grad_x[2 * i + 1] = db.d;
}
