// VanPrismX - Equirectangular HDRI to Cubemap Conversion (writes into VK_IMAGE_VIEW_TYPE_2D_ARRAY)

struct PushConstants {
    uint faceResolution;
};

[[vk::push_constant]]
PushConstants pc;

[[vk::binding(0, 0)]]
Texture2D<float4> equirectTexture;

[[vk::binding(1, 0)]]
SamplerState linearSampler;

[[vk::binding(2, 0)]]
RWTexture2DArray<float4> cubemapFaces;

// Maps cubemap face index [0..5] (+X, -X, +Y, -Y, +Z, -Z) and face UV in [-1, 1]^2 to unit direction.
float3 CubemapFaceDirection(uint face, float2 uv) {
    switch (face) {
        case 0u: return normalize(float3( 1.0, -uv.y, -uv.x)); // +X
        case 1u: return normalize(float3(-1.0, -uv.y,  uv.x)); // -X
        case 2u: return normalize(float3( uv.x,  1.0,  uv.y)); // +Y
        case 3u: return normalize(float3( uv.x, -1.0, -uv.y)); // -Y
        case 4u: return normalize(float3( uv.x, -uv.y,  1.0)); // +Z
        default: return normalize(float3(-uv.x, -uv.y, -1.0)); // -Z
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    if (dispatchThreadID.x >= pc.faceResolution ||
        dispatchThreadID.y >= pc.faceResolution ||
        dispatchThreadID.z >= 6u) {
        return;
    }

    float2 faceUv = ((float2(dispatchThreadID.xy) + 0.5) / float(pc.faceResolution)) * 2.0 - 1.0;
    float3 dir = CubemapFaceDirection(dispatchThreadID.z, faceUv);

    const float k_InvTwoPi = 0.15915494309;
    const float k_InvPi    = 0.31830988618;
    float2 eqUv = float2(
        atan2(dir.z, dir.x) * k_InvTwoPi + 0.5,
        acos(clamp(dir.y, -1.0, 1.0)) * k_InvPi
    );

    float4 color = equirectTexture.SampleLevel(linearSampler, eqUv, 0.0);
    cubemapFaces[dispatchThreadID] = float4(color.rgb, 1.0);
}
