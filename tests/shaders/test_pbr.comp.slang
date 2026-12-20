import common.pbr;
import test_harness;

[[vk::push_constant]]
TestPushConstants pushConstants;

[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
    GpuTestResult* res = pushConstants.result;

    // 1. D_GGX non-negative and finite across roughness boundary values
    float roughnessValues[4] = { 0.0, 0.04, 0.5, 1.0 };
    for (uint i = 0u; i < 4u; ++i) {
        float r = roughnessValues[i];
        float alpha = max(r * r, 0.002);
        float d1 = D_GGX(1.0, alpha);
        float d0 = D_GGX(0.0, alpha);
        ExpectTrue(res, 10u + i, !isnan(d1) && !isinf(d1) && d1 >= 0.0);
        ExpectTrue(res, 20u + i, !isnan(d0) && !isinf(d0) && d0 >= 0.0);
    }

    // 2. V_SmithGGXCorrelated and EvaluateDirectPBR at grazing angles (zero NaN/Inf)
    float visZero = V_SmithGGXCorrelated(0.0, 0.0, 0.25);
    ExpectFinite(res, 30u, visZero);
    ExpectTrue(res, 31u, visZero >= 0.0);

    PbrSurface s;
    s.albedo = float3(0.8, 0.8, 0.8);
    s.normal = float3(0.0, 0.0, 1.0);
    s.geometricNormal = float3(0.0, 0.0, 1.0);
    s.emissive = float3(0.0);
    s.metallic = 0.0;
    s.roughness = 0.5;
    s.occlusion = 1.0;
    s.f0 = float3(0.04);

    float3 grazingOut = EvaluateDirectPBR(s, float3(1.0, 0.0, 0.0), float3(0.0, 1.0, 0.0), float3(3.0), float2(0.8, 0.1));
    ExpectFinite3(res, 32u, grazingOut);
    ExpectNear(res, 33u, grazingOut.x, 0.0, 1e-6);

    float3 frontOut = EvaluateDirectPBR(s, float3(0.0, 0.0, 1.0), float3(0.0, 0.0, 1.0), float3(3.0), float2(0.9, 0.05));
    ExpectFinite3(res, 34u, frontOut);
    ExpectTrue(res, 35u, frontOut.x > 0.0 && frontOut.y > 0.0 && frontOut.z > 0.0);

    // 3. BC5 normal decode reconstructs positive unit Z before normalScale
    float3 bc5Flat = DecodeNormalMap(float4(0.5, 0.5, 0.0, 1.0), 1.0, true);
    ExpectFinite3(res, 40u, bc5Flat);
    ExpectNear(res, 41u, length(bc5Flat), 1.0, 1e-4);
    ExpectNear(res, 42u, bc5Flat.z, 1.0, 1e-3);

    float3 bc5Scaled = DecodeNormalMap(float4(0.75, 0.5, 0.0, 1.0), 2.0, true);
    ExpectFinite3(res, 43u, bc5Scaled);
    ExpectNear(res, 44u, length(bc5Scaled), 1.0, 1e-4);
    ExpectTrue(res, 45u, bc5Scaled.x > 0.0 && bc5Scaled.z > 0.0);

    // 4. Geometric Specular AA monotonically increases roughness and clamps to 1.0
    float filtered = ApplyGeometricSpecularAA(0.25, float3(0.4, 0.0, 0.0), float3(0.0, 0.4, 0.0));
    ExpectFinite(res, 50u, filtered);
    ExpectTrue(res, 51u, filtered >= 0.25 && filtered <= 1.0);
}
