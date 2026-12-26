// VanPrismX - GPU-Driven Compute Meshlet Culler (Frustum + Cone + Hi-Z Nanite 4x4 + Subgroup Compaction)
import common.gpu_types;
import common.bindless;
import common.hiz_cull;

struct ComputeCullPushConstants {
    uint64_t frameUniformsAddr;
    uint64_t cullCountersAddr;
    uint cullingFlags; // bit 0: frustum, bit 1: cone
    uint isPhase2;     // 0 = Phase 1 (all meshlets), 1 = Phase 2 (phase2Candidates)
    uint _pad0;
    uint _pad1;
};

[[vk::push_constant]]
ComputeCullPushConstants pushConstants;

bool IsFrustumVisible(float3 center, float radius, GpuCullingParams* params) {
    [unroll]
    for (int i = 0; i < 6; ++i) {
        if (dot(params->frustumPlanes[i].xyz, center) + params->frustumPlanes[i].w < -radius) {
            return false;
        }
    }
    return true;
}

bool IsConeVisible(float3 center, float radius, float3 coneAxis, float coneCutoff, float3 cameraPos) {
    if (coneCutoff >= 1.0) return true;
    float3 diff = center - cameraPos;
    return dot(diff, coneAxis) < (coneCutoff * length(diff) + radius);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    GpuFrameUniforms* frame = (GpuFrameUniforms*)pushConstants.frameUniformsAddr;
    GpuCullCounters* counters = (GpuCullCounters*)pushConstants.cullCountersAddr;

    uint tid = dispatchThreadID.x;
    uint workCount = (pushConstants.isPhase2 == 0u) ? frame->totalMeshlets : counters->phase2CandidateCount;

    // Hoist dispatch-uniform model scale out of per-thread branch (1 sqrt instead of 3)
    float3 col0 = float3(frame->modelMatrix[0][0], frame->modelMatrix[1][0], frame->modelMatrix[2][0]);
    float3 col1 = float3(frame->modelMatrix[0][1], frame->modelMatrix[1][1], frame->modelMatrix[2][1]);
    float3 col2 = float3(frame->modelMatrix[0][2], frame->modelMatrix[1][2], frame->modelMatrix[2][2]);
    float maxScale = sqrt(max(dot(col0, col0), max(dot(col1, col1), dot(col2, col2))));

    bool emitOpaque = false;
    bool emitMask = false;
    bool emitPhase2Candidate = false;
    bool isFrustumCulled = false;
    bool isConeCulled = false;
    bool isPhase1HiZOccluded = false;
    uint meshletID = 0u;

    if (tid < workCount) {
        if (pushConstants.isPhase2 == 0u) {
            meshletID = tid;
        } else {
            uint* candidates = (uint*)frame->phase2CandidatesAddr;
            meshletID = candidates[tid];
        }

        bool isMask = (meshletID >= frame->opaqueMeshletCount);
        MeshletBounds* boundsArray = (MeshletBounds*)frame->meshletBoundsAddr;
        MeshletBounds b = boundsArray[meshletID];

        float3 worldCenter = mul(frame->modelMatrix, float4(b.center, 1.0)).xyz;
        float worldRadius = b.radius * maxScale;

        if (pushConstants.isPhase2 == 0u) {
            GpuCullingParams* params = (GpuCullingParams*)frame->cullingParamsAddr;

            bool frustumVisible = true;
            if ((pushConstants.cullingFlags & 1u) != 0u && frame->cullingParamsAddr != 0u) {
                frustumVisible = IsFrustumVisible(worldCenter, worldRadius, params);
            }

            if (!frustumVisible) {
                isFrustumCulled = true;
            } else {
                bool coneVisible = true;
                if ((pushConstants.cullingFlags & 2u) != 0u && b.coneCutoff < 1.0 && frame->cullingParamsAddr != 0u) {
                    Meshlet* meshlets = (Meshlet*)frame->meshletsAddr;
                    bool isDoubleSided = (meshlets[meshletID].flags & k_MeshletFlagDoubleSided) != 0u;
                    if (!isDoubleSided) {
                        float3 worldAxis = mul((float3x3)frame->modelMatrix, b.coneAxis);
                        float axisLen = length(worldAxis);
                        if (axisLen > 0.0001) {
                            worldAxis /= axisLen;
                            coneVisible = IsConeVisible(worldCenter, worldRadius, worldAxis, b.coneCutoff, params->cameraPos.xyz);
                        }
                    }
                }

                if (!coneVisible) {
                    isConeCulled = true;
                } else {
                    bool hizOccluded = false;
                    bool runHiZ = ((frame->hizFlags & k_HiZFlagEnableHiZ) != 0u) &&
                                  ((frame->hizFlags & k_HiZFlagHistoryValid) != 0u) &&
                                  (frame->hizParams.w != 0u);
                    if (runHiZ) {
                        float3 prevViewCenter = mul(frame->prevView, float4(worldCenter, 1.0)).xyz;
                        float4 aabbUV;
                        if (ProjectSphereViewToUV(prevViewCenter, worldRadius, frame->prevProjParams.z,
                                                  frame->prevProjParams.x, frame->prevProjParams.y, aabbUV)) {
                            float sphereDepth = ComputeSphereClosestDepthReverseZ(
                                prevViewCenter, worldRadius, frame->prevProjParams.z, frame->prevProjParams.w
                            );
                            hizOccluded = IsOccludedHiZ_Nanite4x4(
                                g_textures[frame->hizParams.w], frame->hizParams.xy, frame->hizParams.z,
                                aabbUV, sphereDepth
                            );
                        }
                    }

                    if (hizOccluded) {
                        isPhase1HiZOccluded = true;
                        if ((frame->hizFlags & k_HiZFlagEnableTwoPhase) != 0u) {
                            emitPhase2Candidate = true;
                        }
                    } else {
                        emitOpaque = !isMask;
                        emitMask = isMask;
                    }
                }
            }
        } else {
            // Phase 2: candidates already passed frustum + cone in Phase 1; test against current-frame Hi-Z
            bool hizOccluded = false;
            if (frame->hizParams.w != 0u) {
                float3 viewCenter = mul(frame->view, float4(worldCenter, 1.0)).xyz;
                float4 aabbUV;
                if (ProjectSphereViewToUV(viewCenter, worldRadius, frame->projParams.z,
                                          frame->projParams.x, frame->projParams.y, aabbUV)) {
                    float sphereDepth = ComputeSphereClosestDepthReverseZ(
                        viewCenter, worldRadius, frame->projParams.z, frame->projParams.w
                    );
                    hizOccluded = IsOccludedHiZ_Nanite4x4(
                        g_textures[frame->hizParams.w], frame->hizParams.xy, frame->hizParams.z,
                        aabbUV, sphereDepth
                    );
                }
            }

            if (!hizOccluded) {
                emitOpaque = !isMask;
                emitMask = isMask;
            }
        }
    }

    // All 64 threads remain active through subgroup ballot compaction (uniform control flow).
    uint opaqueWaveCount = WaveActiveCountBits(emitOpaque);
    if (opaqueWaveCount > 0u) {
        uint laneOffset = WavePrefixCountBits(emitOpaque);
        uint groupBase = 0u;
        if (WaveIsFirstLane()) {
            if (pushConstants.isPhase2 == 0u) {
                InterlockedAdd(counters->phase1VisibleOpaque, opaqueWaveCount, groupBase);
            } else {
                InterlockedAdd(counters->phase2VisibleOpaque, opaqueWaveCount, groupBase);
            }
        }
        groupBase = WaveReadLaneFirst(groupBase);
        uint phaseBase = (pushConstants.isPhase2 == 0u) ? 0u : counters->phase1VisibleOpaque;
        if (emitOpaque) {
            uint* dstOpaque = (uint*)frame->visibleOpaqueIdsAddr;
            dstOpaque[phaseBase + groupBase + laneOffset] = meshletID;
        }
    }

    uint maskWaveCount = WaveActiveCountBits(emitMask);
    if (maskWaveCount > 0u) {
        uint laneOffset = WavePrefixCountBits(emitMask);
        uint groupBase = 0u;
        if (WaveIsFirstLane()) {
            if (pushConstants.isPhase2 == 0u) {
                InterlockedAdd(counters->phase1VisibleMask, maskWaveCount, groupBase);
            } else {
                InterlockedAdd(counters->phase2VisibleMask, maskWaveCount, groupBase);
            }
        }
        groupBase = WaveReadLaneFirst(groupBase);
        uint phaseBase = (pushConstants.isPhase2 == 0u) ? 0u : counters->phase1VisibleMask;
        if (emitMask) {
            uint* dstMask = (uint*)frame->visibleMaskIdsAddr;
            dstMask[phaseBase + groupBase + laneOffset] = meshletID;
        }
    }

    uint p2CandWaveCount = WaveActiveCountBits(emitPhase2Candidate);
    if (p2CandWaveCount > 0u) {
        uint laneOffset = WavePrefixCountBits(emitPhase2Candidate);
        uint groupBase = 0u;
        if (WaveIsFirstLane()) {
            InterlockedAdd(counters->phase2CandidateCount, p2CandWaveCount, groupBase);
        }
        groupBase = WaveReadLaneFirst(groupBase);
        if (emitPhase2Candidate) {
            uint* dstCand = (uint*)frame->phase2CandidatesAddr;
            dstCand[groupBase + laneOffset] = meshletID;
        }
    }

    uint totalVisibleWave = opaqueWaveCount + maskWaveCount;
    uint frustumWave = WaveActiveCountBits(isFrustumCulled);
    uint coneWave = WaveActiveCountBits(isConeCulled);
    uint p1OccWave = WaveActiveCountBits(isPhase1HiZOccluded);

    if (frame->cullingOutputAddr != 0u && WaveIsFirstLane()) {
        GpuCullingOutputs* outPtr = (GpuCullingOutputs*)frame->cullingOutputAddr;
        // Write only phase1Visible / phase2Rescued on GPU (visibleMeshlets summed on CPU readback to halve atomics).
        if (totalVisibleWave > 0u) {
            if (pushConstants.isPhase2 == 0u) {
                InterlockedAdd(outPtr->phase1Visible, totalVisibleWave);
            } else {
                InterlockedAdd(outPtr->phase2Rescued, totalVisibleWave);
            }
        }
        if (frustumWave > 0u) {
            InterlockedAdd(outPtr->frustumCulled, frustumWave);
        }
        if (coneWave > 0u) {
            InterlockedAdd(outPtr->coneCulled, coneWave);
        }
        if (p1OccWave > 0u) {
            InterlockedAdd(outPtr->phase1Occluded, p1OccWave);
        }
    }
}
