// VanPrismX - Visibility Buffer Debug Visualization Helpers
module visbuffer_debug;

import common.gpu_types;
import common.bindless;

public float3 GetMeshletDebugColor(uint id) {
    uint hash = id * 747796405u + 2891336453u;
    hash = ((hash >> ((hash >> 28u) + 4u)) ^ hash) * 277803737u;
    hash = (hash >> 22u) ^ hash;
    return float3(
        float((hash >> 0) & 0xFF) / 255.0,
        float((hash >> 8) & 0xFF) / 255.0,
        float((hash >> 16) & 0xFF) / 255.0
    );
}

public float3 GetMipHeatmapColor(float lod) {
    float t = saturate(lod / 6.0);
    float3 c0 = float3(0.05, 0.25, 0.95); // Mip 0: Blue
    float3 c1 = float3(0.05, 0.85, 0.35); // Mip 2: Green
    float3 c2 = float3(0.95, 0.85, 0.10); // Mip 4: Yellow
    float3 c3 = float3(0.95, 0.15, 0.05); // Mip 6+: Red
    if (t < 0.333) return lerp(c0, c1, t * 3.0);
    if (t < 0.666) return lerp(c1, c2, (t - 0.333) * 3.0);
    return lerp(c2, c3, (t - 0.666) * 3.0);
}

public float3 SampleHiZMipPreview(
    uint hizTexIdx,
    int hizMipPreview,
    uint2 hizExtent,
    uint2 pixelCoord,
    uint2 screenExtent
) {
    uint mip = min(uint(hizMipPreview), 31u);
    uint2 mipDim = max(hizExtent >> mip, uint2(1u, 1u));
    float2 uv = (float2(pixelCoord) + float2(0.5, 0.5)) / float2(screenExtent);
    int2 tc = clamp(int2(floor(uv * float2(mipDim))), int2(0, 0), int2(mipDim) - int2(1, 1));
    float d = g_textures[hizTexIdx].Load(int3(tc, int(mip))).r;
    float visVal = sqrt(sqrt(saturate(d * 100.0)));
    return float3(visVal, visVal, visVal);
}

public float3 GetHiZPhaseDebugColor(uint isPhase2) {
    return (isPhase2 != 0u) ? float3(0.95, 0.15, 0.85) : float3(0.15, 0.85, 0.25);
}

// Heatmap ramp for RT MASK Proceed() iteration count (normalizedIters = saturate(iters / 16.0)).
public float3 GetProceedHeatmapColor(float normalizedIters) {
    float t = saturate(normalizedIters);
    float3 c0 = float3(0.05, 0.15, 0.55); // 0 iters: dark blue
    float3 c1 = float3(0.05, 0.85, 0.35); // ~4 iters: green
    float3 c2 = float3(0.95, 0.85, 0.10); // ~8 iters: yellow
    float3 c3 = float3(0.95, 0.12, 0.05); // 16+ iters: bright red
    if (t < 0.25) return lerp(c0, c1, t * 4.0);
    if (t < 0.50) return lerp(c1, c2, (t - 0.25) * 4.0);
    return lerp(c2, c3, (t - 0.50) * 2.0);
}

// Evaluates material-stage debug modes (2: Normals, 4: Albedo, 5: ORM, 6: Mip-LOD, 7: Tangent).
public bool TryEvaluateMaterialDebugMode(
    uint debugMode,
    float3 shadedNormal,
    float3 baseColor,
    float4 ormSample,
    GpuMaterial mat,
    float2 dUVdx,
    float2 dUVdy,
    float3 tangentWorld,
    out float3 outColor
) {
    outColor = float3(0.0);
    if (debugMode == 2u) {
        outColor = shadedNormal * 0.5 + 0.5;
        return true;
    }
    if (debugMode == 4u) {
        outColor = baseColor;
        return true;
    }
    if (debugMode == 5u) {
        float ao = lerp(1.0, ormSample.r, mat.occlusionStrength);
        float rough = saturate(ormSample.g * mat.roughnessFactor);
        float metal = saturate(ormSample.b * mat.metallicFactor);
        outColor = float3(ao, rough, metal);
        return true;
    }
    if (debugMode == 6u) {
        float2 texSize = GetBindlessTextureSize(mat.baseColorTexIdx);
        float2 dxTex = dUVdx * texSize;
        float2 dyTex = dUVdy * texSize;
        float rho = max(dot(dxTex, dxTex), dot(dyTex, dyTex));
        float lod = max(0.0, 0.5 * log2(max(rho, 1e-8)));
        outColor = GetMipHeatmapColor(lod);
        return true;
    }
    if (debugMode == 7u) {
        outColor = tangentWorld * 0.5 + 0.5;
        return true;
    }
    return false;
}
