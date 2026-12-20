import common.barycentrics;
import test_harness;

[[vk::push_constant]]
TestPushConstants pushConstants;

[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
    GpuTestResult* res = pushConstants.result;
    float2 extent = float2(128.0, 128.0);

    // 1. Centroid of regular triangle -> lambda == (1/3, 1/3, 1/3)
    float4 p0 = float4(-0.5, -0.5, 0.5, 1.0);
    float4 p1 = float4( 0.5, -0.5, 0.5, 1.0);
    float4 p2 = float4( 0.0,  0.5, 0.5, 1.0);
    float2 s0 = ((p0.xy / p0.w) * 0.5 + 0.5) * extent;
    float2 s1 = ((p1.xy / p1.w) * 0.5 + 0.5) * extent;
    float2 s2 = ((p2.xy / p2.w) * 0.5 + 0.5) * extent;
    float2 centroid = (s0 + s1 + s2) / 3.0;

    BarycentricDeriv bary = ComputeAnalyticalBarycentrics(p0, p1, p2, centroid, extent);
    ExpectNear(res, 1u, bary.lambda.x, 1.0 / 3.0, 1e-5);
    ExpectNear(res, 2u, bary.lambda.y, 1.0 / 3.0, 1e-5);
    ExpectNear(res, 3u, bary.lambda.z, 1.0 / 3.0, 1e-5);
    ExpectFinite3(res, 4u, bary.ddx);
    ExpectFinite3(res, 5u, bary.ddy);

    // 2. Degenerate sliver triangle -> finite lambda, ddx, ddy
    float4 d0 = float4(0.0, 0.0, 0.5, 1.0);
    float4 d1 = float4(0.5, 0.0, 0.5, 1.0);
    float4 d2 = float4(0.25, 0.0, 0.5, 1.0);
    BarycentricDeriv deg = ComputeAnalyticalBarycentrics(d0, d1, d2, float2(64.0, 64.0), extent);
    ExpectFinite3(res, 6u, deg.lambda);
    ExpectFinite3(res, 7u, deg.ddx);
    ExpectFinite3(res, 8u, deg.ddy);

    // 3. Near-plane guard (w <= 0) -> finite fallback
    float4 nw0 = float4(-0.5, -0.5, 0.5, -1.0);
    BarycentricDeriv nw = ComputeAnalyticalBarycentrics(nw0, p1, p2, centroid, extent);
    ExpectFinite3(res, 9u, nw.lambda);
    ExpectFinite3(res, 10u, nw.ddx);
    ExpectFinite3(res, 11u, nw.ddy);

    // 4. Perspective-correct analytical ddx/ddy vs central finite differences
    float4 q0 = float4(-0.6, -0.4, 0.5, 1.0);
    float4 q1 = float4( 1.2, -0.8, 0.6, 2.0);
    float4 q2 = float4( 0.2,  1.5, 0.7, 3.0);
    float2 qCenter = float2(64.0, 64.0);
    float h = 0.05;

    BarycentricDeriv qBary = ComputeAnalyticalBarycentrics(q0, q1, q2, qCenter, extent);
    BarycentricDeriv qXp   = ComputeAnalyticalBarycentrics(q0, q1, q2, qCenter + float2(h, 0.0), extent);
    BarycentricDeriv qXm   = ComputeAnalyticalBarycentrics(q0, q1, q2, qCenter - float2(h, 0.0), extent);
    BarycentricDeriv qYp   = ComputeAnalyticalBarycentrics(q0, q1, q2, qCenter + float2(0.0, h), extent);
    BarycentricDeriv qYm   = ComputeAnalyticalBarycentrics(q0, q1, q2, qCenter - float2(0.0, h), extent);

    float3 fdX = (qXp.lambda - qXm.lambda) / (2.0 * h);
    float3 fdY = (qYp.lambda - qYm.lambda) / (2.0 * h);

    ExpectNear(res, 12u, qBary.ddx.x, fdX.x, 1e-4);
    ExpectNear(res, 13u, qBary.ddx.y, fdX.y, 1e-4);
    ExpectNear(res, 14u, qBary.ddx.z, fdX.z, 1e-4);
    ExpectNear(res, 15u, qBary.ddy.x, fdY.x, 1e-4);
    ExpectNear(res, 16u, qBary.ddy.y, fdY.y, 1e-4);
    ExpectNear(res, 17u, qBary.ddy.z, fdY.z, 1e-4);
}
