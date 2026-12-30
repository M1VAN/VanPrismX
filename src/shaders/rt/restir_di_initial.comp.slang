// VanPrismX - ReSTIR DI Stage 2: Initial RIS (M=16) + 1 Inline RayQuery Visibility Ray
// Ref: Bitterli et al. (SIGGRAPH 2020) ReSTIR DI Algorithm 3; Wachter & Binder (RTG 2019) OffsetRayOrigin.
import common.gpu_types;
import common.bindless;
import common.restir_di;
import common.rt_shadow;

struct RestirInitialPushConstants {
    uint64_t frameUniformsAddr;
    uint64_t presampledLightsAddr;
    uint64_t outReservoirsAddr;
    uint2 screenExtent;
    uint _pad0;
    uint _pad1;
};

[[vk::push_constant]]
RestirInitialPushConstants pc;

// Set 1: Push Descriptors (VisibilityBuffer, TLAS)
[[vk::binding(0, 1)]]
Texture2D<uint2> visibilityTexture;

[[vk::binding(1, 1)]]
RaytracingAccelerationStructure tlas;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID) {
    uint2 pixelCoord = dispatchThreadID.xy;
    if (pixelCoord.x >= pc.screenExtent.x || pixelCoord.y >= pc.screenExtent.y) {
        return;
    }

    uint pixelIdx = pixelCoord.y * pc.screenExtent.x + pixelCoord.x;
    GpuFrameUniforms* frame = (GpuFrameUniforms*)pc.frameUniformsAddr;
    GpuDiReservoir* outReservoirs = (GpuDiReservoir*)pc.outReservoirsAddr;

    RestirSurface surf = DecodeRestirSurface(frame, visibilityTexture, pixelCoord, pc.screenExtent);
    if (!surf.valid) {
        outReservoirs[pixelIdx] = CreateEmptyReservoir();
        return;
    }

    GpuPresampledLight* presampled = (GpuPresampledLight*)pc.presampledLightsAddr;
    GpuEmissiveTriangle* emissiveTris = (GpuEmissiveTriangle*)frame->emissiveTrianglesAddr;

    uint tileIdx = (groupID.x * 73856093u ^ groupID.y * 19349663u ^ frame->frameIndex * 83492791u) & (k_RestirTileCount - 1u);
    uint tileBase = tileIdx * k_RestirTileSize;

    uint rng = (pixelIdx * 1973u) ^ (frame->frameIndex * 9277u + 26699u);
    PcgHash(rng);

    GpuDiReservoir r = CreateEmptyReservoir();
    const uint k_InitialCandidates = 16u;
    float3 chosenF = float3(0.0);
    float3 chosenL = float3(0.0, 1.0, 0.0);
    float chosenTMax = 0.0;

    for (uint c = 0u; c < k_InitialCandidates; ++c) {
        uint slot = tileBase + (PcgHash(rng) & (k_RestirTileSize - 1u));
        GpuPresampledLight cand = presampled[slot];
        if (cand.lightIndex == k_RestirLightNone || cand.invPdf <= 0.0) {
            continue;
        }

        uint octLightN = 0u;
        if (cand.lightIndex != k_RestirLightHdri && frame->emissiveTrianglesAddr != 0u) {
            GpuEmissiveTriangle tri = emissiveTris[cand.lightIndex];
            float3 rawCross = cross(tri.p1 - tri.p0, tri.p2 - tri.p0);
            float3 n = (dot(rawCross, rawCross) > 1e-12) ? normalize(rawCross) : float3(0.0, 1.0, 0.0);
            octLightN = OctEncodeNormal(n);
        }

        float3 L;
        float tMax;
        float3 F = EvaluateRestirLightContribution(
            surf, cand.positionOrDir, cand.lightIndex, octLightN, cand.radiance, L, tMax
        );
        float pHat = Rec709Luminance(F);
        float w = pHat * cand.invPdf;

        r.weightSum += w;
        if (w > 0.0 && Rand01(rng) * r.weightSum < w) {
            r.targetPosOrDir = cand.positionOrDir;
            r.lightIndex     = cand.lightIndex;
            r.radiance       = cand.radiance;
            r.octLightNormal = octLightN;
            r.targetPdf      = pHat;
            r.randomSeed     = (slot ^ (frame->frameIndex * 2654435761u)) | 1u;
            chosenF          = F;
            chosenL          = L;
            chosenTMax       = tMax;
        }
    }

    r.M = 1u;
    if (r.lightIndex != k_RestirLightNone && r.targetPdf > 0.0 && r.weightSum > 0.0) {
        // Initial RIS UCW (Bitterli et al. SIGGRAPH 2020 Algorithm 3): W = (1 / pHat(Y)) * (1 / M_init) * sum(w_i)
        r.W = r.weightSum / (float(k_InitialCandidates) * r.targetPdf);

        // 1 inline RayQuery visibility ray for the winning RIS candidate
        float3 origin = OffsetRayOrigin(surf.worldPos, surf.faceNormal);
        uint proceedIters = 0u;
        float vis = TraceSunShadowRay(tlas, frame, origin, chosenL, chosenTMax, proceedIters);
        if (vis <= 0.0) {
            r.W = 0.0;
            r.weightSum = 0.0;
            r.targetPdf = 0.0;
            r.lightIndex = k_RestirLightNone;
            r.randomSeed = 0u;
            r.rgbVectorWeight = float3(0.0);
        } else {
            r.rgbVectorWeight = chosenF * r.W;
        }
    } else {
        r.W = 0.0;
        r.lightIndex = k_RestirLightNone;
        r.randomSeed = 0u;
        r.rgbVectorWeight = float3(0.0);
    }

    outReservoirs[pixelIdx] = r;
}
