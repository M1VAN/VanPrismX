import common.hiz_cull;
import test_harness;

[[vk::push_constant]]
TestPushConstants pushConstants;

[[vk::binding(0, 0)]]
Texture2D<float4> g_hizTex;

float2 ProjectPointToUV(float3 p, float P00, float P11) {
    float ndcX = (p.x * P00) / (-p.z);
    float ndcY = (-p.y * P11) / (-p.z); // Vulkan Y-down flip
    return float2(ndcX * 0.5 + 0.5, ndcY * 0.5 + 0.5);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
    GpuTestResult* res = pushConstants.result;

    // Perspective camera: fovY = 60 deg, aspect = 16/9, zNear = 0.1, zFar = 1000.0
    const float zNear = 0.1;
    const float zFar = 1000.0;
    const float P11 = 1.0 / tan(radians(30.0));
    const float P00 = P11 / (16.0 / 9.0);

    // 1. Near-plane guard (-C.z - r <= zNear) -> returns false (conservatively visible)
    float4 aabbNear;
    bool okNear = ProjectSphereViewToUV(float3(0.0, 0.0, -0.5), 0.45, zNear, P00, P11, aabbNear);
    ExpectTrue(res, 1u, !okNear);

    // 2. Sphere behind camera (C.z > 0) -> returns false
    float4 aabbBehind;
    bool okBehind = ProjectSphereViewToUV(float3(0.0, 0.0, 2.0), 0.5, zNear, P00, P11, aabbBehind);
    ExpectTrue(res, 2u, !okBehind);

    // 2b. Off-screen sphere completely outside [0, 1]^2 -> returns false (clamped empty box)
    float4 aabbOffscreen;
    bool okOffscreen = ProjectSphereViewToUV(float3(50.0, 0.0, -5.0), 0.5, zNear, P00, P11, aabbOffscreen);
    ExpectTrue(res, 3u, !okOffscreen);

    // 3. Analytical bounds conservatively enclose all 26 surface points AND stay tight (centered + off-center)
    float3 centers[2] = { float3(0.0, 0.0, -5.0), float3(1.2, -0.7, -4.5) };
    float radii[2] = { 0.8, 0.65 };

    for (int s = 0; s < 2; ++s) {
        float3 C = centers[s];
        float r = radii[s];
        float4 aabb;
        bool ok = ProjectSphereViewToUV(C, r, zNear, P00, P11, aabb);
        ExpectTrue(res, 10u + uint(s), ok);
        ExpectTrue(res, 12u + uint(s), (aabb.x >= 0.0) && (aabb.y >= 0.0) && (aabb.z <= 1.0) && (aabb.w <= 1.0));

        bool allInside = true;
        float2 sampleMin = float2(1.0, 1.0);
        float2 sampleMax = float2(0.0, 0.0);
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    if (dx == 0 && dy == 0 && dz == 0) continue;
                    float3 dir = normalize(float3(float(dx), float(dy), float(dz)));
                    float2 uv = ProjectPointToUV(C + dir * r, P00, P11);
                    sampleMin = min(sampleMin, uv);
                    sampleMax = max(sampleMax, uv);
                    if (uv.x < aabb.x - 1e-4 || uv.x > aabb.z + 1e-4 ||
                        uv.y < aabb.y - 1e-4 || uv.y > aabb.w + 1e-4) {
                        allInside = false;
                    }
                }
            }
        }
        ExpectTrue(res, 14u + uint(s), allInside);
        // Tightness: analytical AABB must stay close to the 26-point projected hull (rejects trivial [0,0,1,1])
        float2 aabbSize = aabb.zw - aabb.xy;
        float2 sampleSize = sampleMax - sampleMin;
        ExpectTrue(res, 16u + uint(s), (aabbSize.x < sampleSize.x * 1.15) && (aabbSize.y < sampleSize.y * 1.15));
    }

    // 4. Exact finite Reverse-Z closest depth checks
    float dNear = ComputeSphereClosestDepthReverseZ(float3(0.0, 0.0, -0.5), 0.4, zNear, zFar);
    ExpectNear(res, 20u, dNear, 1.0, 1e-5);

    float dFar = ComputeSphereClosestDepthReverseZ(float3(0.0, 0.0, -1001.0), 1.0, zNear, zFar);
    ExpectNear(res, 21u, dFar, 0.0, 1e-5);

    float dBeyondFar = ComputeSphereClosestDepthReverseZ(float3(0.0, 0.0, -2000.0), 1.0, zNear, zFar);
    ExpectNear(res, 22u, dBeyondFar, 0.0, 1e-5);

    float dMid = ComputeSphereClosestDepthReverseZ(float3(0.0, 0.0, -5.0), 1.0, zNear, zFar);
    float expectedMid = (zNear * zFar) / ((zFar - zNear) * 4.0) - zNear / (zFar - zNear);
    ExpectNear(res, 23u, dMid, expectedMid, 1e-5);

    // 5. IsOccludedHiZ_Nanite4x4 against synthetic 16x16 (5-mip) Hi-Z (x < 8 -> 0.75, x >= 8 -> 0.0 sky)
    const uint2 hizDim = uint2(16u, 16u);
    const uint mipCount = 5u;

    // 5a. Strictly behind left-half occluder (0.50 < 0.75) -> occluded
    bool occBehind = IsOccludedHiZ_Nanite4x4(g_hizTex, hizDim, mipCount, float4(0.05, 0.10, 0.40, 0.90), 0.50);
    ExpectTrue(res, 30u, occBehind);

    // 5b. In front of left-half occluder (0.80 > 0.75) -> visible
    bool occFront = IsOccludedHiZ_Nanite4x4(g_hizTex, hizDim, mipCount, float4(0.05, 0.10, 0.40, 0.90), 0.80);
    ExpectTrue(res, 31u, !occFront);

    // 5c. Exact depth tie (0.75 == 0.75) -> conservatively visible (strict <)
    bool occTie = IsOccludedHiZ_Nanite4x4(g_hizTex, hizDim, mipCount, float4(0.05, 0.10, 0.40, 0.90), 0.75);
    ExpectTrue(res, 32u, !occTie);

    // 5d. Footprint touching sky texels (x >= 8 -> 0.0) -> minDepth == 0.0 -> never occluded
    bool occSky = IsOccludedHiZ_Nanite4x4(g_hizTex, hizDim, mipCount, float4(0.20, 0.20, 0.55, 0.80), 0.01);
    ExpectTrue(res, 33u, !occSky);
}
