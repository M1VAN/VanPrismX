// VanPrismX - ReSTIR DI Stage 4: Temporal Reprojection + 2-Stage Spatial Reuse (Reciprocal -> Compatibility-Guided)
// Academic Citations:
// - Lin et al., "Generalized Resampled Importance Sampling: Foundations of ReSTIR" (GRIS),
//   ACM Trans. Graph. (SIGGRAPH 2022), Vol. 41, No. 4, Equations 2, 19, 38 & Sections 6.2, 6.4.
// - Kettunen et al., "Reciprocal Reuse, Vector Weights, and Adaptive Duplication Capping for ReSTIR"
//   (NVIDIA Research 2026), Sections 3, 5, 6.3.
// - Compatibility-Guided Neighbor Selection for ReSTIR (NVIDIA Research 2026), Equations 14-15.
// - Efraimidis & Spirakis (2006), A-ES Reservoir Sampling Without Replacement.
import common.gpu_types;
import common.bindless;
import common.restir_di;
import common.rt_shadow;

struct RestirReusePushConstants {
    uint64_t frameUniformsAddr;
    uint64_t currReservoirsAddr;
    uint64_t prevReservoirsAddr;
    uint64_t outReservoirsAddr;
    uint2 screenExtent;
    uint reuseTexIndex;  // 0, 1, or 2 selecting frame->restirReuseTexIdx[reuseTexIndex]
    uint reuseTexSize;   // 254, 230, or 210
    int2 reuseOffset;    // Per-frame random tile shift
    uint reuseTransform; // bit 0: flipX, bit 1: flipY, bit 2: transpose
    uint historyValid;   // 1 if prevReservoirs holds valid previous frame
};

[[vk::push_constant]]
RestirReusePushConstants pc;

// Set 1: Push Descriptors
[[vk::binding(0, 1)]]
Texture2D<uint2> visibilityTexture;

[[vk::binding(1, 1)]]
RaytracingAccelerationStructure tlas;

[[vk::binding(2, 1)]]
Texture2D<float> duplicationTexture;

[[vk::binding(3, 1)]]
[[vk::image_format("rg8i")]]
Texture2D<int2> reciprocalReuseTex;

[[vk::binding(4, 1)]]
RWTexture2D<float4> outDirectRadiance;

[[vk::binding(5, 1)]]
RWTexture2D<uint> outSeedTexture;

// Evaluates mutual involution offset from the tileable RG8_SINT Reciprocal Reuse Texture.
int2 FetchReciprocalOffset(int2 p) {
    int W = int(pc.reuseTexSize);
    int2 q = p + pc.reuseOffset;
    if ((pc.reuseTransform & 4u) != 0u) {
        q = q.yx;
    }
    if ((pc.reuseTransform & 1u) != 0u) {
        q.x = -q.x;
    }
    if ((pc.reuseTransform & 2u) != 0u) {
        q.y = -q.y;
    }
    int2 tc = int2(((q.x % W) + W) % W, ((q.y % W) + W) % W);
    int2 d = reciprocalReuseTex.Load(int3(tc, 0));
    if ((pc.reuseTransform & 1u) != 0u) {
        d.x = -d.x;
    }
    if ((pc.reuseTransform & 2u) != 0u) {
        d.y = -d.y;
    }
    if ((pc.reuseTransform & 4u) != 0u) {
        d = d.yx;
    }
    return d;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 pixelCoord = dispatchThreadID.xy;
    if (pixelCoord.x >= pc.screenExtent.x || pixelCoord.y >= pc.screenExtent.y) {
        return;
    }

    uint pixelIdx = pixelCoord.y * pc.screenExtent.x + pixelCoord.x;
    GpuFrameUniforms* frame = (GpuFrameUniforms*)pc.frameUniformsAddr;
    GpuDiReservoir* currReservoirs = (GpuDiReservoir*)pc.currReservoirsAddr;
    GpuDiReservoir* prevReservoirs = (GpuDiReservoir*)pc.prevReservoirsAddr;
    GpuDiReservoir* outReservoirs  = (GpuDiReservoir*)pc.outReservoirsAddr;

    RestirSurface surf = DecodeRestirSurface(frame, visibilityTexture, pixelCoord, pc.screenExtent);
    if (!surf.valid) {
        outReservoirs[pixelIdx] = CreateEmptyReservoir();
        outDirectRadiance[pixelCoord] = float4(0.0, 0.0, 0.0, 0.0);
        outSeedTexture[pixelCoord] = 0u;
        return;
    }

    GpuDiReservoir canonical = currReservoirs[pixelIdx];
    uint rng = (pixelIdx * 2654435761u) ^ (frame->frameIndex * 2246822519u + 3266489917u);
    PcgHash(rng);

    // -------------------------------------------------------------------------
    // 1. Temporal Reprojection + Adaptive Duplication Cap (Kettunen et al. 2026 §5)
    // -------------------------------------------------------------------------
    GpuDiReservoir temporal = canonical;
    if (pc.historyValid != 0u) {
        float4 prevClip = mul(frame->prevViewProj, float4(surf.worldPos, 1.0));
        // Guard against mirror-wrap reprojection when point was behind previous camera plane.
        if (prevClip.w > 1e-5) {
            float2 prevUv = (prevClip.xy / prevClip.w) * 0.5 + 0.5;
            if (all(prevUv >= 0.0) && all(prevUv < 1.0)) {
                uint2 prevCoord = uint2(prevUv * float2(pc.screenExtent));
                prevCoord = min(prevCoord, pc.screenExtent - 1u);
                uint prevIdx = prevCoord.y * pc.screenExtent.x + prevCoord.x;
                GpuDiReservoir prevR = prevReservoirs[prevIdx];

                // Gate on prevR.M > 0 (do NOT skip occluded history prevR.W == 0, so occluded confidence properly dilutes canonical).
                if (prevR.M > 0u) {
                    float dupD = duplicationTexture.Load(int3(prevCoord, 0));
                    uint capM = max(1u, uint(round(ComputeAdaptiveTemporalCap(dupD, 20.0))));
                    prevR.M = min(prevR.M, capM);

                    float pHatPrevAtCurr = 0.0;
                    if (prevR.lightIndex != k_RestirLightNone && prevR.W > 0.0) {
                        float3 prevL;
                        float prevTMax;
                        float3 prevF = EvaluateRestirLightContribution(
                            surf, prevR.targetPosOrDir, prevR.lightIndex, prevR.octLightNormal, prevR.radiance,
                            prevL, prevTMax
                        );
                        float rawPHat = Rec709Luminance(prevF);
                        if (rawPHat > 0.0) {
                            // Verify visibility of temporal light at current surface to prevent shadow ghosting/light leaking.
                            float3 origin = OffsetRayOrigin(surf.worldPos, surf.faceNormal);
                            uint proceedIters = 0u;
                            float vis = TraceSunShadowRay(tlas, frame, origin, prevL, prevTMax, proceedIters);
                            pHatPrevAtCurr = (vis > 0.0) ? rawPHat : 0.0;
                        }
                    }

                    float mCurr = float(canonical.M);
                    float mPrev = float(prevR.M);
                    float mTotal = max(mCurr + mPrev, 1.0);

                    // 2-reservoir Defensive Pairwise MIS (GRIS Eq. 38)
                    float mPrevWeight;
                    float mCurrContrib;
                    EvalDefensivePairwiseMis(
                        mCurr, mPrev, mPrev,
                        pHatPrevAtCurr, prevR.targetPdf,
                        canonical.targetPdf, canonical.targetPdf,
                        mPrevWeight, mCurrContrib
                    );
                    float mCurrWeight = (mCurr / mTotal) + mCurrContrib;

                    float wCurr = mCurrWeight * canonical.targetPdf * canonical.W;
                    float wPrev = mPrevWeight * pHatPrevAtCurr * prevR.W;

                    GpuDiReservoir combined = CreateEmptyReservoir();
                    combined.M = canonical.M + prevR.M;
                    combined.weightSum = wCurr + wPrev;

                    bool pickPrev = (wPrev > 0.0) && (Rand01(rng) * combined.weightSum < wPrev);
                    if (pickPrev) {
                        combined.targetPosOrDir = prevR.targetPosOrDir;
                        combined.lightIndex     = prevR.lightIndex;
                        combined.radiance       = prevR.radiance;
                        combined.octLightNormal = prevR.octLightNormal;
                        combined.targetPdf      = pHatPrevAtCurr;
                        combined.randomSeed     = prevR.randomSeed;
                    } else if (wCurr > 0.0) {
                        combined.targetPosOrDir = canonical.targetPosOrDir;
                        combined.lightIndex     = canonical.lightIndex;
                        combined.radiance       = canonical.radiance;
                        combined.octLightNormal = canonical.octLightNormal;
                        combined.targetPdf      = canonical.targetPdf;
                        combined.randomSeed     = canonical.randomSeed;
                    }

                    // GRIS UCW finalization (Lin et al. SIGGRAPH 2022 Eq. 19): W = sum(w_i) / pHat(Y) (NO extra /M!)
                    combined.W = (combined.targetPdf > 0.0) ? (combined.weightSum / combined.targetPdf) : 0.0;
                    temporal = combined;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Spatial Reuse (Strictly 2-Stage: Reciprocal Pair -> Compatibility-Guided)
    //    Collects 1 mutual Reciprocal neighbor + up to 3 unique Compatibility-Guided neighbors.
    // -------------------------------------------------------------------------
    int2 neighborCoords[4] = { int2(0), int2(0), int2(0), int2(0) };
    uint neighborCount = 0u;

    // Stage 2A: 1 mutual Reciprocal Reuse neighbor (Kettunen et al. 2026 §3)
    int2 recCoord = int2(pixelCoord) + FetchReciprocalOffset(int2(pixelCoord));
    if (recCoord.x >= 0 && recCoord.y >= 0 &&
        recCoord.x < int(pc.screenExtent.x) && recCoord.y < int(pc.screenExtent.y)) {
        neighborCoords[neighborCount++] = recCoord;
    }

    // Stage 2B: Compatibility-Guided Neighbor Selection via R2 disk + A-ES without replacement
    // (NVIDIA Research 2026 Eqs. 14-15; Efraimidis & Spirakis 2006)
    const uint k_MaxCompatNeighbors = 3u;
    const uint k_CandidateDraws = 12u;
    const float k_DiskRadius = 36.0;
    float camDist = max(length(frame->cameraPosAndExposure.xyz - surf.worldPos), 0.1);
    float2 r2Seed = float2(Rand01(rng), Rand01(rng));

    int2 bestCoords[3] = { int2(0), int2(0), int2(0) };
    float bestKeys[3] = { 1e30, 1e30, 1e30 };
    uint validBest = 0u;
    uint highCompatCount = 0u;

    for (uint k = 0u; k < k_CandidateDraws; ++k) {
        float2 diskPt = ConcentricSampleDisk(SampleR2(k + 1u, r2Seed)) * k_DiskRadius;
        int2 candCoord = int2(pixelCoord) + int2(round(diskPt));
        if (candCoord.x < 0 || candCoord.y < 0 ||
            candCoord.x >= int(pc.screenExtent.x) || candCoord.y >= int(pc.screenExtent.y) ||
            all(candCoord == int2(pixelCoord))) {
            continue;
        }
        if (neighborCount > 0u && all(candCoord == neighborCoords[0])) {
            continue;
        }
        bool dupBest = false;
        for (uint s = 0u; s < k_MaxCompatNeighbors; ++s) {
            if (bestKeys[s] < 1e29 && all(candCoord == bestCoords[s])) {
                dupBest = true;
            }
        }
        if (dupBest) {
            continue;
        }

        float3 candPos;
        float3 candNormal;
        if (!DecodeRestirPosNormal(frame, visibilityTexture, uint2(candCoord), pc.screenExtent, candPos, candNormal)) {
            continue;
        }

        float h = ComputeNeighborCompatibility(surf.worldPos, surf.pbr.normal, candPos, candNormal, camDist);
        if (h <= 1e-4) {
            continue;
        }

        // A-ES key: -log(u) / h, keeping k_MaxCompatNeighbors smallest keys (without replacement)
        float key = -log(max(Rand01(rng), 1e-7)) / h;
        uint worstIdx = 0u;
        for (uint s = 1u; s < k_MaxCompatNeighbors; ++s) {
            if (bestKeys[s] > bestKeys[worstIdx]) {
                worstIdx = s;
            }
        }
        if (key < bestKeys[worstIdx]) {
            bestKeys[worstIdx] = key;
            bestCoords[worstIdx] = candCoord;
            validBest = min(validBest + 1u, k_MaxCompatNeighbors);
        }

        if (h > 0.5) {
            ++highCompatCount;
            if (highCompatCount > k_MaxCompatNeighbors && validBest == k_MaxCompatNeighbors) {
                break; // Early stopping once > M high-compatibility candidates are found
            }
        }
    }

    for (uint s = 0u; s < k_MaxCompatNeighbors; ++s) {
        if (bestKeys[s] < 1e29) {
            neighborCoords[neighborCount++] = bestCoords[s];
        }
    }

    // -------------------------------------------------------------------------
    // 3. Confidence-Weighted O(M) Defensive Pairwise MIS + Zero-Cost Vector Color Weights
    //    Streamed without a GpuDiReservoir[4] VGPR array; evaluates true pHat_i(Y_c) on each neighbor!
    //    (GRIS Eq. 38 + Kettunen et al. 2026 §6.3)
    // -------------------------------------------------------------------------
    float mNeighborSum = 0.0;
    for (uint i = 0u; i < neighborCount; ++i) {
        uint nIdx = uint(neighborCoords[i].y) * pc.screenExtent.x + uint(neighborCoords[i].x);
        mNeighborSum += float(currReservoirs[nIdx].M);
    }

    float mCurr = float(temporal.M);
    float mTotal = max(mCurr + mNeighborSum, 1.0);
    float canonicalMisWeight = mCurr / mTotal;

    GpuDiReservoir finalR = CreateEmptyReservoir();
    finalR.M = temporal.M;

    float3 vectorAccum = float3(0.0);

    for (uint i = 0u; i < neighborCount; ++i) {
        uint nIdx = uint(neighborCoords[i].y) * pc.screenExtent.x + uint(neighborCoords[i].x);
        GpuDiReservoir nR = currReservoirs[nIdx];
        if (nR.M == 0u) {
            continue;
        }
        finalR.M += nR.M;

        float3 nL;
        float nTMax;
        float3 nF = EvaluateRestirLightContribution(
            surf, nR.targetPosOrDir, nR.lightIndex, nR.octLightNormal, nR.radiance, nL, nTMax
        );
        float pHatCurrAtN = Rec709Luminance(nF);

        // Evaluate canonical/temporal light on neighbor's surface for exact GRIS Defensive Pairwise MIS pHat_i(Y_c).
        float pHatNAtCurr = 0.0;
        if (temporal.lightIndex != k_RestirLightNone && temporal.targetPdf > 0.0) {
            RestirSurface nSurf = DecodeRestirSurface(frame, visibilityTexture, uint2(neighborCoords[i]), pc.screenExtent);
            if (nSurf.valid) {
                float3 dummyL;
                float dummyTMax;
                float3 cAtNF = EvaluateRestirLightContribution(
                    nSurf, temporal.targetPosOrDir, temporal.lightIndex, temporal.octLightNormal, temporal.radiance,
                    dummyL, dummyTMax
                );
                pHatNAtCurr = Rec709Luminance(cAtNF);
            }
        }

        float mNWeight;
        float mCContrib;
        EvalDefensivePairwiseMis(
            mCurr, float(nR.M), mNeighborSum,
            pHatCurrAtN, nR.targetPdf,
            temporal.targetPdf, pHatNAtCurr,
            mNWeight, mCContrib
        );
        canonicalMisWeight += mCContrib;

        float wN = mNWeight * pHatCurrAtN * nR.W;
        if (wN > 0.0) {
            // Re-verify visibility on shifted neighbor light to keep spatial reuse bias-free
            float3 origin = OffsetRayOrigin(surf.worldPos, surf.faceNormal);
            uint proceedIters = 0u;
            float vis = TraceSunShadowRay(tlas, frame, origin, nL, nTMax, proceedIters);
            if (vis > 0.0) {
                // Zero-Cost Vector Color Weight (Kettunen et al. 2026 §6.3)
                vectorAccum += mNWeight * nF * nR.W;
                finalR.weightSum += wN;
                if (Rand01(rng) * finalR.weightSum < wN) {
                    finalR.targetPosOrDir = nR.targetPosOrDir;
                    finalR.lightIndex     = nR.lightIndex;
                    finalR.radiance       = nR.radiance;
                    finalR.octLightNormal = nR.octLightNormal;
                    finalR.targetPdf      = pHatCurrAtN;
                    finalR.randomSeed     = nR.randomSeed;
                }
            }
        }
    }

    // Add canonical/temporal reservoir with accumulated Defensive Pairwise MIS weight
    if (temporal.lightIndex != k_RestirLightNone && temporal.W > 0.0 && temporal.targetPdf > 0.0) {
        float3 cL;
        float cTMax;
        float3 cF = EvaluateRestirLightContribution(
            surf, temporal.targetPosOrDir, temporal.lightIndex, temporal.octLightNormal, temporal.radiance, cL, cTMax
        );
        float pHatC = Rec709Luminance(cF);
        float wC = canonicalMisWeight * pHatC * temporal.W;
        if (wC > 0.0) {
            vectorAccum += canonicalMisWeight * cF * temporal.W;
            finalR.weightSum += wC;
            if (Rand01(rng) * finalR.weightSum < wC) {
                finalR.targetPosOrDir = temporal.targetPosOrDir;
                finalR.lightIndex     = temporal.lightIndex;
                finalR.radiance       = temporal.radiance;
                finalR.octLightNormal = temporal.octLightNormal;
                finalR.targetPdf      = pHatC;
                finalR.randomSeed     = temporal.randomSeed;
            }
        }
    }

    // Finalize GRIS UCW: W = sum(w_i) / pHat(Y) (NO double division by M!)
    float rawW = (finalR.targetPdf > 0.0) ? (finalR.weightSum / finalR.targetPdf) : 0.0;
    if (isnan(rawW) || isinf(rawW) || rawW < 0.0) {
        rawW = 0.0;
        finalR.lightIndex = k_RestirLightNone;
        finalR.randomSeed = 0u;
    }
    if (any(isnan(vectorAccum)) || any(isinf(vectorAccum))) {
        vectorAccum = float3(0.0);
    }
    // Clamp well below FP16 max (65504) to prevent +Inf firefly poisoning on grazing high-HDRI specular hits.
    vectorAccum = clamp(vectorAccum, float3(0.0), float3(500.0));

    finalR.W = rawW;
    finalR.rgbVectorWeight = vectorAccum;

    outReservoirs[pixelIdx] = finalR;
    outDirectRadiance[pixelCoord] = float4(vectorAccum, 1.0);
    outSeedTexture[pixelCoord] = finalR.randomSeed;
}
