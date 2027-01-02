// VanPrismX - ReSTIR DI Stage 1: Flux-Weighted Emissive & Non-Uniform Z++ HDRI Light Presampling
// Builds 128 tiles x 1024 candidates per frame so Initial RIS achieves coherent L1 cache hits.
// Ref: Bitterli et al. (SIGGRAPH 2020) ReSTIR DI; Ahmed, Pharr & Huang (SIGGRAPH Asia 2026) Non-Uniform Z++.
import common.gpu_types;
import common.bindless;
import common.restir_di;
import common.hdri_sampling;

struct RestirPresamplePushConstants {
    uint64_t frameUniformsAddr;
    uint64_t presampledLightsAddr;
    uint totalCandidates;
    uint _pad;
};

[[vk::push_constant]]
RestirPresamplePushConstants pc;

uint BinarySearchCdf(float* cdf, uint count, float u) {
    uint lo = 0u;
    uint hi = count - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (cdf[mid] < u) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint idx = dispatchThreadID.x;
    if (idx >= pc.totalCandidates) {
        return;
    }

    GpuFrameUniforms* frame = (GpuFrameUniforms*)pc.frameUniformsAddr;
    GpuPresampledLight* outLights = (GpuPresampledLight*)pc.presampledLightsAddr;

    bool hasEmissive = (frame->emissiveTriangleCount > 0u) && (frame->emissiveTrianglesAddr != 0u) && (frame->emissiveCdfAddr != 0u);
    bool hasHdri     = ((frame->rtFlags & k_RtFlagEnableHdriLights) != 0u) &&
                       (frame->hdriSatRectsAddr != 0u) && (frame->prefilteredEnvCubemapIdx != 0u);

    GpuPresampledLight light;
    light.positionOrDir = float3(0.0);
    light.invPdf        = 0.0;
    light.radiance      = float3(0.0);
    light.lightIndex    = k_RestirLightNone;

    if (!hasEmissive && !hasHdri) {
        outLights[idx] = light;
        return;
    }

    uint rng = idx ^ (frame->frameIndex * 1664525u + 1013904223u);
    PcgHash(rng);

    float pHdri = (hasEmissive && hasHdri) ? 0.5 : (hasHdri ? 1.0 : 0.0);
    bool pickHdri = hasHdri && (!hasEmissive || Rand01(rng) < pHdri);

    if (pickHdri) {
        float4* satRects = (float4*)frame->hdriSatRectsAddr;
        // Hash per-candidate index so every 1024-entry tile covers all 4096 SAT leaves uniformly (no 8x8 tile lock).
        uint V = reversebits(PcgHash(rng));
        float3 dir;
        float pdfOmega;
        SampleHdriNonUniformZpp(V, satRects, dir, pdfOmega);

        float3 envRad = g_cubemaps[frame->prefilteredEnvCubemapIdx - 1u]
            .SampleLevel(g_samplers[k_SamplerLinearClampNoMips], dir, 0.0)
            .rgb;

        light.positionOrDir = dir;
        light.invPdf        = (pdfOmega > 1e-7) ? (1.0 / (pdfOmega * pHdri)) : 0.0;
        light.radiance      = envRad;
        light.lightIndex    = k_RestirLightHdri;
    } else {
        float pEmissive = 1.0 - pHdri;
        float* cdf = (float*)frame->emissiveCdfAddr;
        GpuEmissiveTriangle* tris = (GpuEmissiveTriangle*)frame->emissiveTrianglesAddr;

        uint triIdx = BinarySearchCdf(cdf, frame->emissiveTriangleCount, Rand01(rng));
        GpuEmissiveTriangle tri = tris[triIdx];

        // Uniform triangle sampling (Osada et al. 2002 / PBRT): b0 = 1 - sqrt(r1), b1 = r2 * sqrt(r1)
        float sqR1 = sqrt(Rand01(rng));
        float r2 = Rand01(rng);
        float b0 = 1.0 - sqR1;
        float b1 = r2 * sqR1;
        float b2 = 1.0 - b0 - b1;

        float3 samplePos = tri.p0 * b0 + tri.p1 * b1 + tri.p2 * b2;
        float pTri = tri.flux / max(frame->totalEmissiveFlux, 1e-6);
        float pArea = pTri / max(tri.area, 1e-8);

        light.positionOrDir = samplePos;
        light.invPdf        = (pArea > 1e-8) ? (1.0 / (pArea * pEmissive)) : 0.0;
        light.radiance      = tri.radiance;
        light.lightIndex    = triIdx;
    }

    outLights[idx] = light;
}
