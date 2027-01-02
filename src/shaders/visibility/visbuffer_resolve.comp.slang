// VanPrismX - Modular Tile-Based Visibility Buffer PBR Resolve (16x16 tiles, Analytical SampleGrad + Split-Sum IBL)
import common.gpu_types;
import common.bindless;
import common.barycentrics;
import common.pbr;
import common.ibl;
import common.visbuffer_debug;
import common.spatial_hash_grid;

struct ResolvePushConstants {
    uint64_t frameUniformsAddr;
    uint2 screenExtent;
    uint hizTexIdx;
    int hizMipPreview;
    uint2 hizExtent;
    uint shadowMaskTexIdx;
    uint restirDiTexIdx;
    uint restirDupTexIdx;
    uint diffuseGiTexIdx;
    uint specularGiTexIdx;
    uint guideNormalDepthTexIdx;
    uint accumFrameCount;
    uint _pad;
};

[[vk::push_constant]]
ResolvePushConstants pushConstants;

// Set 0 is BindlessHeap (g_textures[], g_samplers[16], g_cubemaps[])
// Set 1 is Push Descriptors for per-pass targets
[[vk::binding(0, 1)]]
Texture2D<uint2> visibilityTexture;

[[vk::binding(1, 1)]]
RWTexture2D<float4> outputHdrTexture;

[[vk::binding(2, 1)]]
RWTexture2D<float4> accumHdrTexture;

struct DecodedSurface {
    float3 worldPos;
    float3 V;
    float2 uv;
    float2 dUVdx;
    float2 dUVdy;
    float3 interpN;
    float3 dNdx;
    float3 dNdy;
    float3 interpT;
    float tanSign;
    float3 baryLambda;
    GpuMaterial mat;
};

float3 EvaluateSkyBackground(GpuFrameUniforms* frame, float2 pixelCenter, float2 extent) {
    if (frame->debugMode == 8u) {
        return float3(1.0, 1.0, 1.0); // White Furnace background
    }
    float2 ndc = (pixelCenter / extent) * 2.0 - 1.0;
    float4 worldNear = mul(frame->invViewProj, float4(ndc, 1.0, 1.0));
    float4 worldMid  = mul(frame->invViewProj, float4(ndc, 0.5, 1.0));
    float3 rayDir = normalize((worldMid.xyz / worldMid.w) - (worldNear.xyz / worldNear.w));
    if (frame->prefilteredEnvCubemapIdx != 0u) {
        return g_cubemaps[frame->prefilteredEnvCubemapIdx - 1u]
            .SampleLevel(g_samplers[k_SamplerLinearClampNoMips], rayDir, 0.0)
            .rgb;
    }
    return EvaluateProceduralSky(
        rayDir,
        normalize(frame->sunDirAndIntensity.xyz),
        frame->sunColorAndSkyFallback.rgb,
        frame->sunColorAndSkyFallback.w
    );
}

DecodedSurface DecodeVisBufferSurface(
    GpuFrameUniforms* frame,
    uint meshletID,
    uint primitiveID,
    float2 pixelCenter,
    float2 extent
) {
    Meshlet* meshlets = (Meshlet*)frame->meshletsAddr;
    Meshlet meshlet = meshlets[meshletID];

    uint8_t* meshletTriangles = (uint8_t*)frame->meshletTrianglesAddr;
    uint triOffset = meshlet.triangleOffset + primitiveID * 3u;
    uint i0 = uint(meshletTriangles[triOffset + 0u]);
    uint i1 = uint(meshletTriangles[triOffset + 1u]);
    uint i2 = uint(meshletTriangles[triOffset + 2u]);

    uint* meshletVertices = (uint*)frame->meshletVerticesAddr;
    uint gIdx0 = meshletVertices[meshlet.vertexOffset + i0];
    uint gIdx1 = meshletVertices[meshlet.vertexOffset + i1];
    uint gIdx2 = meshletVertices[meshlet.vertexOffset + i2];

    VertexPosition* positions = (VertexPosition*)frame->vertexPositionsAddr;
    VertexAttribute* attrs    = (VertexAttribute*)frame->vertexAttributesAddr;

    float3 pos0 = positions[gIdx0].position;
    float3 pos1 = positions[gIdx1].position;
    float3 pos2 = positions[gIdx2].position;
    VertexAttribute a0 = attrs[gIdx0];
    VertexAttribute a1 = attrs[gIdx1];
    VertexAttribute a2 = attrs[gIdx2];

    float4 p0 = mul(frame->viewProj, float4(pos0, 1.0));
    float4 p1 = mul(frame->viewProj, float4(pos1, 1.0));
    float4 p2 = mul(frame->viewProj, float4(pos2, 1.0));
    BarycentricDeriv bary = ComputeAnalyticalBarycentrics(p0, p1, p2, pixelCenter, extent);

    DecodedSurface ds;
    ds.baryLambda = bary.lambda;
    float3 worldPos = Interpolate3(pos0, pos1, pos2, bary.lambda);
    ds.worldPos = worldPos;
    ds.V = normalize(frame->cameraPosAndExposure.xyz - worldPos);

    ds.uv    = Interpolate2(a0.uv, a1.uv, a2.uv, bary.lambda);
    ds.dUVdx = Interpolate2(a0.uv, a1.uv, a2.uv, bary.ddx);
    ds.dUVdy = Interpolate2(a0.uv, a1.uv, a2.uv, bary.ddy);

    float3 n0 = OctDecode(a0.octNormal, false);
    float3 n1 = OctDecode(a1.octNormal, false);
    float3 n2 = OctDecode(a2.octNormal, false);
    ds.interpN = normalize(Interpolate3(n0, n1, n2, bary.lambda));
    ds.dNdx = Interpolate3(n0, n1, n2, bary.ddx);
    ds.dNdy = Interpolate3(n0, n1, n2, bary.ddy);

    float3 t0 = OctDecode(a0.octTangentAndSign, true);
    float3 t1 = OctDecode(a1.octTangentAndSign, true);
    float3 t2 = OctDecode(a2.octTangentAndSign, true);
    ds.interpT = normalize(Interpolate3(t0, t1, t2, bary.lambda));
    ds.tanSign = DecodeTangentSign(a0.octTangentAndSign);

    GpuMaterial* materials = (GpuMaterial*)frame->materialsAddr;
    ds.mat = materials[meshlet.GetMaterialIndex()];
    if ((ds.mat.flags & k_MaterialFlagDoubleSided) != 0u && dot(ds.interpN, ds.V) < 0.0) {
        ds.interpN = -ds.interpN;
    }
    ApplyTextureTransform(ds.uv, ds.dUVdx, ds.dUVdy, ds.mat.uvOffset, ds.mat.uvScale, ds.mat.uvRotation);
    return ds;
}

float3 ShadePbrMaterial(GpuFrameUniforms* frame, DecodedSurface ds, uint2 pixelCoord) {
    float4 baseSample = SampleBindless2DGrad(ds.mat.baseColorTexIdx, ds.mat.samplerIdx, ds.uv, ds.dUVdx, ds.dUVdy);
    float4 ormSample  = SampleBindless2DGrad(ds.mat.ormTexIdx,       ds.mat.samplerIdx, ds.uv, ds.dUVdx, ds.dUVdy);

    float3x3 TBN = BuildTBN(ds.interpN, ds.interpT, ds.tanSign);
    float3 shadedNormal = ds.interpN;
    if (ds.mat.normalTexIdx != k_FallbackNormalUnorm) {
        float4 normSample = SampleBindless2DGrad(ds.mat.normalTexIdx, ds.mat.samplerIdx, ds.uv, ds.dUVdx, ds.dUVdy);
        bool isBC5 = (ds.mat.flags & k_MaterialFlagNormalMapIsBC5) != 0u;
        float3 tsNormal = DecodeNormalMap(normSample, ds.mat.normalScale, isBC5);
        shadedNormal = normalize(mul(tsNormal, TBN));
    }

    float3 emissiveColor = float3(0.0);
    if (any(ds.mat.emissiveFactor > 0.0)) {
        float4 emisSample = SampleBindless2DGrad(ds.mat.emissiveTexIdx, ds.mat.samplerIdx, ds.uv, ds.dUVdx, ds.dUVdy);
        emissiveColor = emisSample.rgb * ds.mat.emissiveFactor;
    }

    float3 baseColor = baseSample.rgb * ds.mat.baseColorFactor.rgb;
    float3 debugColor;
    if (TryEvaluateMaterialDebugMode(
            frame->debugMode, shadedNormal, baseColor, ormSample, ds.mat, ds.dUVdx, ds.dUVdy, TBN[0], debugColor)) {
        return debugColor;
    }

    PbrSurface s;
    s.albedo = baseColor;
    s.normal = shadedNormal;
    s.geometricNormal = ds.interpN;
    s.emissive = emissiveColor;
    s.metallic = saturate(ormSample.b * ds.mat.metallicFactor);
    float baseRoughness = max(saturate(ormSample.g * ds.mat.roughnessFactor), 0.045);
    s.roughness = max(ApplyGeometricSpecularAA(baseRoughness, ds.dNdx, ds.dNdy), 0.045);
    s.occlusion = lerp(1.0, ormSample.r, ds.mat.occlusionStrength);

    float iorTerm = (ds.mat.ior - 1.0) / max(ds.mat.ior + 1.0, 1e-4);
    float dielectricF0 = iorTerm * iorTerm;
    s.f0 = lerp(float3(dielectricF0), s.albedo, s.metallic);

    if ((ds.mat.flags & k_MaterialFlagUnlit) != 0u) {
        return s.albedo + s.emissive;
    }

    float NdotV = max(dot(s.normal, ds.V), 1e-4);
    float2 dfg = SampleBindless2DLevel(frame->dfgLutTexIdx, k_SamplerLinearClampNoMips, float2(NdotV, s.roughness), 0.0).rg;

    // Debug Mode 8: White Furnace Energy-Conservation Test
    if (frame->debugMode == 8u) {
        s.albedo = float3(1.0, 1.0, 1.0);
        s.occlusion = 1.0;
        s.f0 = lerp(float3(0.04), float3(1.0), s.metallic);
        return EvaluateSplitSumIBL(s, ds.V, dfg, float3(1.0), float3(1.0));
    }

    float3 sunDir = normalize(frame->sunDirAndIntensity.xyz);
    float3 sunRadiance = frame->sunColorAndSkyFallback.rgb * frame->sunDirAndIntensity.w;
    float shadowMask = (pushConstants.shadowMaskTexIdx != 0u)
        ? g_textures[pushConstants.shadowMaskTexIdx].Load(int3(pixelCoord, 0)).r
        : 1.0;
    float3 directLight = EvaluateDirectPBR(s, ds.V, sunDir, sunRadiance, dfg) * shadowMask;
    if (pushConstants.restirDiTexIdx != 0u) {
        directLight += g_textures[pushConstants.restirDiTexIdx].Load(int3(pixelCoord, 0)).rgb;
    }

    float3 indirectLight = float3(0.0);
    float3 R = reflect(-ds.V, s.normal);
    float skyInt = frame->sunColorAndSkyFallback.w;
    float3 prefilteredSpec = EvaluateProceduralPrefilteredEnv(R, s.roughness, sunDir, frame->sunColorAndSkyFallback.rgb, skyInt);

    bool restirIntegratingHdri = (pushConstants.restirDiTexIdx != 0u) && ((frame->rtFlags & k_RtFlagEnableHdriLights) != 0u);
    if (pushConstants.diffuseGiTexIdx != 0u) {
        // 1-Bounce RTGI + SHaRC indirect diffuse & specular (with energy-conserving Fresnel & roughness [0.55, 0.65] blend)
        float3 diffGI = g_textures[pushConstants.diffuseGiTexIdx].Load(int3(pixelCoord, 0)).rgb;
        float3 F = F_Schlick(NdotV, s.f0);
        float3 kD = (1.0 - F) * (1.0 - s.metallic);
        float3 diffuseIndirect = kD * s.albedo * diffGI * s.occlusion;

        // Avoid double-counting sky reflections when ReSTIR DI already integrates HDRI specular directly.
        float3 fallbackSpec = restirIntegratingHdri
            ? float3(0.0)
            : (prefilteredSpec * (s.f0 * dfg.x + dfg.y) * s.occlusion);
        float3 specIndirect = fallbackSpec;
        if (pushConstants.specularGiTexIdx != 0u) {
            float4 specSample = g_textures[pushConstants.specularGiTexIdx].Load(int3(pixelCoord, 0));
            float blend = smoothstep(0.55, 0.65, s.roughness);
            specIndirect = (specSample.a >= 0.0)
                ? lerp(specSample.rgb, fallbackSpec, blend)
                : fallbackSpec;
        }
        indirectLight = diffuseIndirect + specIndirect;
    } else {
        // When ReSTIR DI is already integrating shadowed HDRI lighting, skip unshadowed procedural sky IBL to avoid double lighting.
        if (!restirIntegratingHdri) {
            float3 irradiance = EvaluateProceduralPrefilteredEnv(s.normal, 1.0, sunDir, frame->sunColorAndSkyFallback.rgb, skyInt);
            indirectLight = EvaluateSplitSumIBL(s, ds.V, dfg, irradiance, prefilteredSpec);
        }
    }

    return directLight + indirectLight + s.emissive;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 pixelCoord = dispatchThreadID.xy;
    if (pixelCoord.x >= pushConstants.screenExtent.x || pixelCoord.y >= pushConstants.screenExtent.y) {
        return;
    }

    GpuFrameUniforms* frame = (GpuFrameUniforms*)pushConstants.frameUniformsAddr;

    // 0. Hi-Z Pyramid Mip Preview (debugMode == 9, covers both geometry & sky texels)
    if (frame->debugMode == 9u && pushConstants.hizMipPreview >= 0 && pushConstants.hizTexIdx != 0u &&
        pushConstants.hizExtent.x > 0u && pushConstants.hizExtent.y > 0u) {
        float3 preview = SampleHiZMipPreview(
            pushConstants.hizTexIdx, pushConstants.hizMipPreview, pushConstants.hizExtent, pixelCoord, pushConstants.screenExtent
        );
        outputHdrTexture[pixelCoord] = float4(preview, 1.0);
        return;
    }

    uint2 vis = visibilityTexture[pixelCoord];
    uint rawMeshletID = vis.x;
    uint primitiveID = vis.y;
    float2 extent = float2(pushConstants.screenExtent);
    float2 pixelCenter = float2(pixelCoord) + float2(0.5, 0.5);

    // 1. Sky Background — check sentinel BEFORE unmasking bit 31 phase tag
    if (rawMeshletID == 0xFFFFFFFFu || primitiveID == 0xFFFFFFFFu) {
        float3 skyRgb = EvaluateSkyBackground(frame, pixelCenter, extent);
        if (pushConstants.accumFrameCount > 0u && frame->debugMode == 0u) {
            accumHdrTexture[pixelCoord] = float4(skyRgb, 1.0);
        }
        outputHdrTexture[pixelCoord] = float4(skyRgb, 1.0);
        return;
    }

    uint isPhase2 = (rawMeshletID >> 31u) & 1u;
    uint meshletID = rawMeshletID & 0x7FFFFFFFu;

    // 2. Fast Meshlet Cluster & Hi-Z Two-Phase Debug Modes
    if (frame->debugMode == 1u) {
        outputHdrTexture[pixelCoord] = float4(GetMeshletDebugColor(meshletID), 1.0);
        return;
    }
    if (frame->debugMode == 10u) {
        outputHdrTexture[pixelCoord] = float4(GetHiZPhaseDebugColor(isPhase2), 1.0);
        return;
    }
    if (frame->debugMode == 11u) {
        float shadowMask = (pushConstants.shadowMaskTexIdx != 0u)
            ? g_textures[pushConstants.shadowMaskTexIdx].Load(int3(pixelCoord, 0)).r
            : 1.0;
        outputHdrTexture[pixelCoord] = float4(shadowMask, shadowMask, shadowMask, 1.0);
        return;
    }
    if (frame->debugMode == 12u) {
        float3 visCol = float3(0.0);
        if (pushConstants.guideNormalDepthTexIdx != 0u && pushConstants.diffuseGiTexIdx != 0u) {
            float3 gNorm = g_textures[pushConstants.guideNormalDepthTexIdx].Load(int3(pixelCoord, 0)).xyz;
            float hitT   = g_textures[pushConstants.diffuseGiTexIdx].Load(int3(pixelCoord, 0)).a;
            float hitVis = (hitT >= 0.0) ? saturate(1.0 - exp(-hitT * 0.25)) : 0.0;
            visCol = lerp(gNorm * 0.5 + 0.5, float3(hitVis, hitVis, hitVis), 0.35);
        }
        outputHdrTexture[pixelCoord] = float4(visCol, 1.0);
        return;
    }
    if (frame->debugMode == 15u) {
        float normIters = (pushConstants.shadowMaskTexIdx != 0u)
            ? g_textures[pushConstants.shadowMaskTexIdx].Load(int3(pixelCoord, 0)).r
            : 0.0;
        outputHdrTexture[pixelCoord] = float4(GetProceedHeatmapColor(normIters), 1.0);
        return;
    }
    if (frame->debugMode == 16u) {
        float dupD = (pushConstants.restirDupTexIdx != 0u)
            ? g_textures[pushConstants.restirDupTexIdx].Load(int3(pixelCoord, 0)).r
            : 0.0;
        outputHdrTexture[pixelCoord] = float4(GetProceedHeatmapColor(dupD), 1.0);
        return;
    }

    // 3. Decode Visibility Buffer Surface & Analytical Barycentrics
    DecodedSurface ds = DecodeVisBufferSurface(frame, meshletID, primitiveID, pixelCenter, extent);
    if (frame->debugMode == 3u) {
        outputHdrTexture[pixelCoord] = float4(saturate(ds.baryLambda), 1.0);
        return;
    }
    if (frame->debugMode == 13u) {
        float3 cellCol = HashGridCellDebugColor(
            ds.worldPos, ds.interpN, frame->cameraPosAndExposure.xyz, frame->hashGridMinCellSize
        );
        outputHdrTexture[pixelCoord] = float4(cellCol, 1.0);
        return;
    }

    // 4. Shade PBR Material (or Material-Stage Debug Modes) + Optional Still-Camera Progressive Accumulation
    float3 shadedRgb = ShadePbrMaterial(frame, ds, pixelCoord);
    if (any(isnan(shadedRgb)) || any(isinf(shadedRgb))) {
        shadedRgb = float3(0.0);
    }
    shadedRgb = max(shadedRgb, float3(0.0));
    if (pushConstants.accumFrameCount > 0u && frame->debugMode == 0u) {
        if (pushConstants.accumFrameCount > 1u) {
            float3 prevRgb = accumHdrTexture[pixelCoord].rgb;
            if (any(isnan(prevRgb)) || any(isinf(prevRgb))) {
                prevRgb = shadedRgb;
            }
            shadedRgb = lerp(prevRgb, shadedRgb, 1.0 / float(pushConstants.accumFrameCount));
        }
        accumHdrTexture[pixelCoord] = float4(shadedRgb, 1.0);
    }
    outputHdrTexture[pixelCoord] = float4(shadedRgb, 1.0);
}
