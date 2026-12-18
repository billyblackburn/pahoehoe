// Minimal reproducer: parenthesizing an expression silently suppresses
// warning[E40009] (float literal overflow -> inf) and
// warning[E40010] (float literal underflow -> 0) on all targets.

RWStructuredBuffer<double> x;
RWStructuredBuffer<double> out_buf;

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    double v = x[tid.x];

    // Unparenthesized: emits warning[E40009] and warning[E40010]
    double a = 1.7976931348623157e308;
    double b = 1e-100;

    // Parenthesized: completely silent! Still overflows to +inf / underflows to 0.0
    double c = (1.7976931348623157e308);
    double d = (1e-100);
    bool cmp = (v > 1.7976931348623157e308); // silently becomes (v > +inf) == false

    out_buf[tid.x] = a + b + c + d + (cmp ? 1.0L : 0.0L);
}
