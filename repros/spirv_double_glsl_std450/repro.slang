// Minimal reproducer for shader-slang/slang#14061:
// Double-precision transcendentals emit invalid GLSL.std.450 OpExtInst %double
// on -target spirv -emit-spirv-directly with zero compiler errors, failing spirv-val.
// Notably, exp2(double) already casts through float32 and passes spirv-val,
// while log/log2/log10/exp/sin/cos/tan/asin/acos/atan/sinh/cosh/tanh/pow fail.

RWStructuredBuffer<double> x;
RWStructuredBuffer<double> out_buf;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    double v = x[tid.x];
    out_buf[tid.x] = log(v) + exp(v);
}
