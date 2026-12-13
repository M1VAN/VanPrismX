// VanPrismX - GPU-Driven Task Shader (Frustum + Cone Backface Culling with Double-Sided Support)
import common.gpu_types;

struct MeshletBounds {
    float3 center;
    float radius;
    float3 coneAxis;
    float coneCutoff;
};

struct GpuCullingParams {
    float4 frustumPlanes[6];
    float4 cameraPos;
    float4 _pad;
};

struct GpuCullingOutputs {
    uint visibleMeshlets;
};

struct MeshletPushConstants {
    uint64_t frameUniformsAddr;
    uint meshletOffset;
    uint meshletCount;
    uint cullingFlags;
    uint _pad;
};

[[vk::push_constant]]
MeshletPushConstants pushConstants;

struct TaskPayload {
    uint meshletIndices[32];
};

groupshared TaskPayload s_payload;
groupshared float4 s_planes[6];
groupshared float3 s_cullingCameraPos;

bool IsFrustumVisible(float3 center, float radius) {
    [unroll]
    for (int i = 0; i < 6; ++i) {
        if (dot(s_planes[i].xyz, center) + s_planes[i].w < -radius) {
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

[numthreads(32, 1, 1)]
[shader("amplification")]
void main(
    uint3 groupID : SV_GroupID,
    uint groupThreadID : SV_GroupIndex
) {
    GpuFrameUniforms* frame = (GpuFrameUniforms*)pushConstants.frameUniformsAddr;

    if (groupThreadID == 0u) {
        if (frame->cullingParamsAddr != 0u) {
            GpuCullingParams* params = (GpuCullingParams*)frame->cullingParamsAddr;
            [unroll]
            for (int i = 0; i < 6; ++i) {
                s_planes[i] = params->frustumPlanes[i];
            }
            s_cullingCameraPos = params->cameraPos.xyz;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint localMeshletIdx = groupID.x * 32u + groupThreadID;
    uint meshletID = pushConstants.meshletOffset + localMeshletIdx;
    bool isVisible = false;

    if (localMeshletIdx < pushConstants.meshletCount) {
        MeshletBounds* boundsArray = (MeshletBounds*)frame->meshletBoundsAddr;
        MeshletBounds b = boundsArray[meshletID];

        float3 worldCenter = mul(frame->modelMatrix, float4(b.center, 1.0)).xyz;
        float maxScale = max(
            length(float3(frame->modelMatrix[0][0], frame->modelMatrix[1][0], frame->modelMatrix[2][0])),
            max(
                length(float3(frame->modelMatrix[0][1], frame->modelMatrix[1][1], frame->modelMatrix[2][1])),
                length(float3(frame->modelMatrix[0][2], frame->modelMatrix[1][2], frame->modelMatrix[2][2]))
            )
        );
        float worldRadius = b.radius * maxScale;

        bool frustumVisible = true;
        if ((pushConstants.cullingFlags & 1u) != 0u) {
            frustumVisible = IsFrustumVisible(worldCenter, worldRadius);
        }

        bool coneVisible = true;
        if ((pushConstants.cullingFlags & 2u) != 0u && frustumVisible && b.coneCutoff < 1.0) {
            Meshlet* meshlets = (Meshlet*)frame->meshletsAddr;
            bool isDoubleSided = (meshlets[meshletID].flags & k_MeshletFlagDoubleSided) != 0u;
            if (!isDoubleSided) {
                float3 worldAxis = mul((float3x3)frame->modelMatrix, b.coneAxis);
                float axisLen = length(worldAxis);
                if (axisLen > 0.0001) {
                    worldAxis /= axisLen;
                    coneVisible = IsConeVisible(worldCenter, worldRadius, worldAxis, b.coneCutoff, s_cullingCameraPos);
                }
            }
        }

        isVisible = frustumVisible && coneVisible;
    }

    uint visibleCount = WaveActiveCountBits(isVisible);
    uint localIndex = WavePrefixCountBits(isVisible);

    if (isVisible) {
        s_payload.meshletIndices[localIndex] = meshletID;
    }

    GroupMemoryBarrierWithGroupSync();

    if (groupThreadID == 0u && frame->cullingOutputAddr != 0u && visibleCount > 0u) {
        GpuCullingOutputs* outPtr = (GpuCullingOutputs*)frame->cullingOutputAddr;
        InterlockedAdd(outPtr->visibleMeshlets, visibleCount);
    }

    DispatchMesh(visibleCount, 1u, 1u, s_payload);
}
