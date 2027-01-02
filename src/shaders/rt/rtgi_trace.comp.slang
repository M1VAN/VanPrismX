// VanPrismX - 1-Bounce Diffuse & Specular RTGI + SHaRC World-Space Radiance Cache Trace
// Sequential single-RayQuery scoping prevents VGPR spills on NVIDIA RTX 20+ / AMD RDNA2+.
// Academic Citations:
// - Dupuy & Benyoub, "Sampling Visible GGX Normals with Spherical Caps", CGF (HPG 2023), Vol. 42, No. 8.
// - Ahmed, Pharr & Huang, "Z++: Temporal, Non-Uniform, and 3D Z Sampling", SIGGRAPH Asia 2026 (O2m3).
// - Eric Heitz, "Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs", JCGT 2014, §5.2.
// - Wachter & Binder, "A Fast and Robust Method for Avoiding Self-Intersection", Ray Tracing Gems (2019), Ch. 6.
// - NVIDIA RTXGI / SHaRC (Spatial Hash Radiance Cache, 2023-2026).
import common.gpu_types;
import common.bindless;
import common.barycentrics;
import common.pbr;
import common.ibl;
import common.z_sampling;
import common.rt_shadow;
import common.rt_sampling;
import common.hdri_sampling;
import common.restir_di;
import common.spatial_hash_grid;

struct RtgiTracePushConstants {
    uint64_t frameUniformsAddr;
    uint2 screenExtent;
    uint _pad0;
    uint _pad1;
};

[[vk::push_constant]]
RtgiTracePushConstants pc;

// Set 1: Push Descriptors
[[vk::binding(0, 1)]]
Texture2D<uint2> visibilityTexture;

[[vk::binding(1, 1)]]
RaytracingAccelerationStructure tlas;

[[vk::binding(2, 1)]]
RWTexture2D<float4> outRawDiffuseGI;

[[vk::binding(3, 1)]]
RWTexture2D<float4> outRawSpecularGI;

[[vk::binding(4, 1)]]
RWTexture2D<float4> outGuideNormalDepth;

struct BounceHit {
    bool hit;
    float hitT;
    float3 worldPos;
    float3 faceNormal;
    float3 albedo;
    float3 emissive;
};

float3 EvaluateMissSky(GpuFrameUniforms* frame, float3 dir) {
    if (frame->prefilteredEnvCubemapIdx != 0u) {
        return g_cubemaps[frame->prefilteredEnvCubemapIdx - 1u]
            .SampleLevel(g_samplers[k_SamplerLinearClampNoMips], dir, 0.0)
            .rgb;
    }
    return EvaluateProceduralSky(
        dir,
        normalize(frame->sunDirAndIntensity.xyz),
        frame->sunColorAndSkyFallback.rgb,
        frame->sunColorAndSkyFallback.w
    );
}

// Single-scope closest-hit bounce ray (with MASK alpha-cutout Proceed() test).
// Returns extracted surface attributes so the RayQuery object dies before any follow-up shadow ray.
BounceHit TraceBounceClosestHit(
    RaytracingAccelerationStructure accel,
    GpuFrameUniforms* frame,
    float3 origin,
    float3 dir
) {
    BounceHit res;
    res.hit        = false;
    res.hitT       = 1e4;
    res.worldPos   = origin;
    res.faceNormal = float3(0.0, 1.0, 0.0);
    res.albedo     = float3(0.0);
    res.emissive   = float3(0.0);

    RayDesc ray;
    ray.Origin    = origin;
    ray.Direction = dir;
    ray.TMin      = 0.0;
    ray.TMax      = 1e4;

    RayQuery<RAY_FLAG_SKIP_CLOSEST_HIT_SHADER> q;
    q.TraceRayInline(accel, RAY_FLAG_NONE, 0xFFu, ray);

    uint* rtIndices        = (uint*)frame->rtIndicesAddr;
    uint* rtTriMatPacked   = (uint*)frame->rtTriMaterialAddr;
    VertexAttribute* attrs = (VertexAttribute*)frame->vertexAttributesAddr;
    GpuMaterial* materials = (GpuMaterial*)frame->materialsAddr;

    uint iters = 0u;
    while (q.Proceed() && iters < 256u) {
        ++iters;
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint globalTri = q.CandidatePrimitiveIndex() + frame->opaqueTriangleCount;
            uint i0 = rtIndices[globalTri * 3u + 0u];
            uint i1 = rtIndices[globalTri * 3u + 1u];
            uint i2 = rtIndices[globalTri * 3u + 2u];

            uint matWord = rtTriMatPacked[globalTri >> 1u];
            uint matIdx  = (matWord >> ((globalTri & 1u) * 16u)) & 0xFFFFu;
            GpuMaterial mat = materials[matIdx];

            float2 b = q.CandidateTriangleBarycentrics();
            float b0 = 1.0 - b.x - b.y;
            float2 uv = attrs[i0].uv * b0 + attrs[i1].uv * b.x + attrs[i2].uv * b.y;
            uv = TransformUV(uv, mat.uvOffset, mat.uvScale, mat.uvRotation);

            float alpha = SampleBindless2DLevel(mat.baseColorTexIdx, mat.samplerIdx, uv, 0.0).a * mat.baseColorFactor.a;
            if (alpha >= mat.alphaCutoff) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        return res;
    }

    uint baseTri = (q.CommittedGeometryIndex() == 0u) ? 0u : frame->opaqueTriangleCount;
    uint globalTri = q.CommittedPrimitiveIndex() + baseTri;

    uint i0 = rtIndices[globalTri * 3u + 0u];
    uint i1 = rtIndices[globalTri * 3u + 1u];
    uint i2 = rtIndices[globalTri * 3u + 2u];

    VertexPosition* positions = (VertexPosition*)frame->vertexPositionsAddr;
    float3 p0 = positions[i0].position;
    float3 p1 = positions[i1].position;
    float3 p2 = positions[i2].position;

    float2 b = q.CommittedTriangleBarycentrics();
    float b0 = 1.0 - b.x - b.y;
    float3 hitPos = p0 * b0 + p1 * b.x + p2 * b.y;

    float3 rawCross = cross(p1 - p0, p2 - p0);
    float3 faceN = (dot(rawCross, rawCross) > 1e-12) ? normalize(rawCross) : -dir;
    if (dot(faceN, dir) > 0.0) {
        faceN = -faceN;
    }

    uint matWord = rtTriMatPacked[globalTri >> 1u];
    uint matIdx  = (matWord >> ((globalTri & 1u) * 16u)) & 0xFFFFu;
    GpuMaterial mat = materials[matIdx];

    float2 uv = attrs[i0].uv * b0 + attrs[i1].uv * b.x + attrs[i2].uv * b.y;
    uv = TransformUV(uv, mat.uvOffset, mat.uvScale, mat.uvRotation);

    float3 baseCol = SampleBindless2DLevel(mat.baseColorTexIdx, mat.samplerIdx, uv, 0.0).rgb * mat.baseColorFactor.rgb;
    float4 ormSample = SampleBindless2DLevel(mat.ormTexIdx, mat.samplerIdx, uv, 0.0);
    float metallic = saturate(ormSample.b * mat.metallicFactor);
    float3 emisCol = float3(0.0);
    if (any(mat.emissiveFactor > 0.0)) {
        emisCol = SampleBindless2DLevel(mat.emissiveTexIdx, mat.samplerIdx, uv, 0.0).rgb * mat.emissiveFactor;
    }

    res.hit        = true;
    res.hitT       = q.CommittedRayT();
    res.worldPos   = hitPos;
    res.faceNormal = faceN;
    res.albedo     = baseCol * (1.0 - metallic); // Metals have zero diffuse bounce albedo
    res.emissive   = emisCol;
    return res;
}

uint BinarySearchEmissiveCdf(float* cdf, uint count, float u) {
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

float3 ShadeBounceHit(
    RaytracingAccelerationStructure accel,
    GpuFrameUniforms* frame,
    BounceHit hit,
    float2 uBounce2,
    inout uint rng,
    bool useHashGrid,
    bool writeHashGrid,
    bool excludeDirectEmissive
) {
    float3 directAtHit = float3(0.0);
    float3 shadowOrigin = OffsetRayOrigin(hit.worldPos, hit.faceNormal);

    // 1. Procedural directional Sun NEE (skipped when Sun Intensity == 0)
    if (frame->sunDirAndIntensity.w > 0.0) {
        float3 sunDir = normalize(frame->sunDirAndIntensity.xyz);
        float NdotL = max(dot(hit.faceNormal, sunDir), 0.0);
        if (NdotL > 0.0) {
            uint proceedIters = 0u;
            float shadow1 = TraceSunShadowRay(accel, frame, shadowOrigin, sunDir, 1e4, proceedIters);
            float3 sunRadiance = frame->sunColorAndSkyFallback.rgb * frame->sunDirAndIntensity.w;
            directAtHit += (hit.albedo * (1.0 / k_Pi)) * (sunRadiance * NdotL * shadow1);
        }
    }

    // 2. 1-Sample HDRI / Emissive NEE at bounce hit (enables true indirect GI from HDRI & Bistro lamps at Sun Intensity == 0)
    bool hasEmissive = (frame->emissiveTriangleCount > 0u) && (frame->emissiveTrianglesAddr != 0u) && (frame->emissiveCdfAddr != 0u);
    bool hasHdri     = ((frame->rtFlags & k_RtFlagEnableHdriLights) != 0u) &&
                       (frame->hdriSatRectsAddr != 0u) && (frame->prefilteredEnvCubemapIdx != 0u);
    if (hasHdri || hasEmissive) {
        float pHdri = (hasHdri && hasEmissive) ? 0.5 : (hasHdri ? 1.0 : 0.0);
        bool pickHdri = hasHdri && (!hasEmissive || Rand01(rng) < pHdri);

        if (pickHdri) {
            float4* satRects = (float4*)frame->hdriSatRectsAddr;
            uint V = reversebits(PcgHash(rng));
            float3 envDir;
            float pdfOmega;
            SampleHdriNonUniformZpp(V, satRects, envDir, pdfOmega);
            float NdotL = max(dot(hit.faceNormal, envDir), 0.0);
            if (NdotL > 0.0 && pdfOmega > 1e-6) {
                uint proceedIters = 0u;
                float vis = TraceSunShadowRay(accel, frame, shadowOrigin, envDir, 1e4, proceedIters);
                if (vis > 0.0) {
                    float3 envRad = g_cubemaps[frame->prefilteredEnvCubemapIdx - 1u]
                        .SampleLevel(g_samplers[k_SamplerLinearClampNoMips], envDir, 0.0).rgb;
                    directAtHit += (hit.albedo * (1.0 / k_Pi)) * envRad * (NdotL / (pdfOmega * pHdri));
                }
            }
        } else {
            float pEmissive = 1.0 - pHdri;
            float* cdf = (float*)frame->emissiveCdfAddr;
            GpuEmissiveTriangle* tris = (GpuEmissiveTriangle*)frame->emissiveTrianglesAddr;
            uint triIdx = BinarySearchEmissiveCdf(cdf, frame->emissiveTriangleCount, Rand01(rng));
            GpuEmissiveTriangle tri = tris[triIdx];

            float sqR1 = sqrt(Rand01(rng));
            float r2 = Rand01(rng);
            float b0 = 1.0 - sqR1;
            float b1 = r2 * sqR1;
            float b2 = 1.0 - b0 - b1;
            float3 lightPos = tri.p0 * b0 + tri.p1 * b1 + tri.p2 * b2;

            float3 toLight = lightPos - hit.worldPos;
            float dist2 = dot(toLight, toLight);
            if (dist2 > 1e-5) {
                float dist = sqrt(dist2);
                float3 L = toLight / dist;
                float NdotL = max(dot(hit.faceNormal, L), 0.0);
                float3 rawN = cross(tri.p1 - tri.p0, tri.p2 - tri.p0);
                float3 lightN = (dot(rawN, rawN) > 1e-12) ? normalize(rawN) : -L;
                float cosLight = max(dot(lightN, -L), 0.0);
                if (NdotL > 0.0 && cosLight > 0.0) {
                    uint proceedIters = 0u;
                    float vis = TraceSunShadowRay(accel, frame, shadowOrigin, L, max(dist - 1e-3, 0.0), proceedIters);
                    if (vis > 0.0) {
                        float pTri = tri.flux / max(frame->totalEmissiveFlux, 1e-6);
                        float pArea = pTri / max(tri.area, 1e-8);
                        float geom = (NdotL * cosLight) / max(dist2, 1e-4);
                        directAtHit += (hit.albedo * (1.0 / k_Pi)) * tri.radiance * (geom / max(pArea * pEmissive, 1e-8));
                    }
                }
            }
        }
    }

    // 3. Query previous frame's read-only resolved SHaRC Hash Grid at a 2nd-bounce surface (hit1 -> hit2)
    // to prevent self-feedback energy explosion (L / (1 - rho)) on open surfaces.
    float3 cachedIndirect = float3(0.0);
    if (useHashGrid && frame->hashGridResolvedAddr != 0u) {
        float3 t2;
        float3 b2;
        BuildOrthonormalBasis(hit.faceNormal, t2, b2);
        float3 localWi2 = SampleCosineHemisphere(uBounce2);
        float3 wi2 = normalize(localWi2.x * t2 + localWi2.y * b2 + localWi2.z * hit.faceNormal);
        BounceHit hit2 = TraceBounceClosestHit(accel, frame, shadowOrigin, wi2);
        if (hit2.hit) {
            GpuHashGridResolvedCell* resolvedGrid = (GpuHashGridResolvedCell*)frame->hashGridResolvedAddr;
            QueryHashGridReadOnly(
                resolvedGrid, hit2.worldPos, hit2.faceNormal,
                frame->cameraPosAndExposure.xyz, frame->hashGridMinCellSize, cachedIndirect
            );
        } else {
            cachedIndirect = EvaluateMissSky(frame, wi2);
        }
    }

    // Exact SHaRC outgoing radiance L_o (cosine-weighted hemisphere integral cancels PI on cachedIndirect).
    float3 bounceDirectAndIndirect = directAtHit + hit.albedo * cachedIndirect;
    float3 fullOutgoingRadiance = bounceDirectAndIndirect + hit.emissive;

    if (writeHashGrid && useHashGrid && frame->hashGridAccumAddr != 0u) {
        GpuHashGridAccumCell* accumGrid = (GpuHashGridAccumCell*)frame->hashGridAccumAddr;
        AccumulateHashGrid(
            accumGrid, hit.worldPos, hit.faceNormal,
            frame->cameraPosAndExposure.xyz, frame->hashGridMinCellSize, fullOutgoingRadiance, frame->frameIndex
        );
    }

    // Exclude 1st-bounce direct emissive when ReSTIR DI already integrates emissive triangles (keeps 2nd+ bounce via SHaRC).
    return excludeDirectEmissive ? bounceDirectAndIndirect : fullOutgoingRadiance;
}

float3 SanitizeRgb(float3 c) {
    if (any(isnan(c)) || any(isinf(c))) {
        return float3(0.0);
    }
    return clamp(c, float3(0.0), float3(1000.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 pixelCoord = dispatchThreadID.xy;
    if (pixelCoord.x >= pc.screenExtent.x || pixelCoord.y >= pc.screenExtent.y) {
        return;
    }

    GpuFrameUniforms* frame = (GpuFrameUniforms*)pc.frameUniformsAddr;
    RestirSurface surf = DecodeRestirSurface(frame, visibilityTexture, pixelCoord, pc.screenExtent);
    if (!surf.valid) {
        outRawDiffuseGI[pixelCoord]     = float4(0.0, 0.0, 0.0, -1.0);
        outRawSpecularGI[pixelCoord]    = float4(0.0, 0.0, 0.0, -1.0);
        outGuideNormalDepth[pixelCoord] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float linearDepth = length(surf.worldPos - frame->cameraPosAndExposure.xyz);
    outGuideNormalDepth[pixelCoord] = float4(surf.pbr.normal, linearDepth);

    bool useHashGrid = (frame->rtFlags & k_RtFlagEnableHashGrid) != 0u;
    bool restirActive = (frame->rtFlags & k_RtFlagEnableRestirDi) != 0u;
    bool suppressDirectHdriMiss = restirActive && ((frame->rtFlags & k_RtFlagEnableHdriLights) != 0u);
    bool suppressDirectEmissive = restirActive && (frame->emissiveTriangleCount > 0u);

    uint zIdx = ComputeTemporalZIndex(pixelCoord, frame->frameIndex);
    float3 o2m3 = SampleO2m3(zIdx, uint3(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u));
    float2 uBounce2 = float2(frac(o2m3.z + 0.75487767), frac(o2m3.y + 0.56984029));
    uint rng = (pixelCoord.y * pc.screenExtent.x + pixelCoord.x) * 1973u ^ (frame->frameIndex * 9277u + 26699u);
    PcgHash(rng);

    float3 T;
    float3 B;
    BuildOrthonormalBasis(surf.pbr.normal, T, B);
    float3 rayOrigin = OffsetRayOrigin(surf.worldPos, surf.faceNormal);

    // -------------------------------------------------------------------------
    // 1. Diffuse 1-Bounce GI (Cosine-Weighted Hemisphere, Albedo-Demodulated)
    // -------------------------------------------------------------------------
    {
        float3 localWi = SampleCosineHemisphere(o2m3.xy);
        float3 wi = normalize(localWi.x * T + localWi.y * B + localWi.z * surf.pbr.normal);
        if (dot(wi, surf.faceNormal) <= 0.0) {
            wi = normalize(surf.faceNormal + 0.25 * (localWi.x * T + localWi.y * B));
        }

        BounceHit diffHit = TraceBounceClosestHit(tlas, frame, rayOrigin, wi);
        float3 bounceRad = diffHit.hit
            ? ShadeBounceHit(tlas, frame, diffHit, uBounce2, rng, useHashGrid, true, suppressDirectEmissive)
            : (suppressDirectHdriMiss ? float3(0.0) : EvaluateMissSky(frame, wi));

        outRawDiffuseGI[pixelCoord] = float4(SanitizeRgb(bounceRad), diffHit.hitT);
    }

    // -------------------------------------------------------------------------
    // 2. Specular 1-Bounce GI (Roughness-Gated <= 0.65, Dupuy & Benyoub VNDF)
    // -------------------------------------------------------------------------
    if (surf.pbr.roughness <= 0.65) {
        float3 Ve = float3(dot(surf.V, T), dot(surf.V, B), max(dot(surf.V, surf.pbr.normal), 1e-4));
        float alpha = max(surf.pbr.roughness * surf.pbr.roughness, 0.002);
        float2 uSpec = float2(frac(o2m3.z + 0.38196601), frac(o2m3.x + 0.61803399));

        float3 localH = SampleGGXVNDF_SphericalCap(Ve, alpha, uSpec);
        float3 H = normalize(localH.x * T + localH.y * B + localH.z * surf.pbr.normal);
        float3 L = reflect(-surf.V, H);

        float NdotL = dot(surf.pbr.normal, L);
        if (NdotL > 0.0 && dot(surf.faceNormal, L) > 0.0) {
            float NdotV = max(dot(surf.pbr.normal, surf.V), 1e-4);
            float VdotH = saturate(dot(surf.V, H));
            float3 F = F_Schlick(VdotH, surf.pbr.f0);
            float g2OverG1 = EvalGgxVndfG2OverG1(NdotV, NdotL, alpha);

            BounceHit specHit = TraceBounceClosestHit(tlas, frame, rayOrigin, L);
            float3 bounceRad = specHit.hit
                ? ShadeBounceHit(tlas, frame, specHit, uBounce2, rng, useHashGrid, false, suppressDirectEmissive)
                : (suppressDirectHdriMiss ? float3(0.0) : EvaluateMissSky(frame, L));

            float3 specThroughput = bounceRad * F * g2OverG1;
            outRawSpecularGI[pixelCoord] = float4(SanitizeRgb(specThroughput), specHit.hitT);
        } else {
            outRawSpecularGI[pixelCoord] = float4(0.0, 0.0, 0.0, -1.0);
        }
    } else {
        outRawSpecularGI[pixelCoord] = float4(0.0, 0.0, 0.0, -1.0);
    }
}
