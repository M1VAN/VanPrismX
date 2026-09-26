struct MeshletBounds {
    float3 center;
    float radius;
    float3 coneApex;
    float coneCutoff;
    float3 coneAxis;
    float padding;
};

struct GpuCullingParams {
    float4 frustumPlanes[6];
    float4 cameraPos;
};

struct GpuCullingOutputs {
    uint visibleMeshlets;
};

struct MeshletPushConstants {
    // 1. Matrices (128 bytes)
    float4x4 modelViewProjection;
    float4x4 modelMatrix;

    // 2. 64-bit BDA Pointers (56 bytes)
    uint64_t vertexBufferAddress;
    uint64_t meshletBufferAddress;
    uint64_t meshletVerticesAddress;
    uint64_t meshletTrianglesAddress;
    uint64_t meshletBoundsAddress;
    uint64_t cullingParamsAddress;
    uint64_t cullingOutputAddress;

    // 3. Scene & Culling Metadata (16 bytes)
    float time;
    uint  totalMeshlets;
    uint  instanceID;
    uint  materialID;
    uint  cullingFlags;
    uint  _pad;
};

[[vk::push_constant]] MeshletPushConstants pushConstants;

struct TaskPayload {
    uint meshletIndices[32];
};

groupshared TaskPayload s_payload;
groupshared float4 s_planes[6]; // Shared frustum planes
groupshared float3 s_cullingCameraPos; // Cached culling camera position

// 1. Extract 6 Frustum Planes from ModelViewProjection Matrix
void ExtractFrustumPlanes(float4x4 m, out float4 planes[6]) {
    // Left:   w + x >= 0
    planes[0] = m[3] + m[0];
    // Right:  w - x >= 0
    planes[1] = m[3] - m[0];
    // Bottom: w + y >= 0
    planes[2] = m[3] + m[1];
    // Top:    w - y >= 0
    planes[3] = m[3] - m[1];
    // Near:   w - z >= 0 (Reverse-Z [1, 0] depth)
    planes[4] = m[3] - m[2];
    // Far:    z >= 0     (Reverse-Z [1, 0] depth)
    planes[5] = m[2];

    // Normalize planes
    for (int i = 0; i < 6; ++i) {
        float len = length(planes[i].xyz);
        planes[i] /= (len > 0.0) ? len : 1.0;
    }
}

// 2. Frustum Culling (Bounding Sphere vs 6 Frustum Planes)
bool IsFrustumVisible(float3 center, float radius, float4 planes[6]) {
    for (int i = 0; i < 6; ++i) {
        if (dot(planes[i].xyz, center) + planes[i].w < -radius) {
            return false; // Enture sphere is outside this plane
        }
    }
    return true;
}

// 3. Singularity-free Cone Culling (Sphere Center & Radius formula)
bool IsConeVisible(float3 center, float radius, float3 coneAxis, float coneCutoff, float3 cameraPos) {
    if (coneCutoff >= 1.0) return true; // Cone covers hemisphere or more, cannot cull
    float3 diff = center - cameraPos;
    return dot(diff, coneAxis) < (coneCutoff * length(diff) + radius);
}

[numthreads(32, 1, 1)] // 1 warp (32 threads per workgroup)
[shader("amplification")]
void main(
    uint3 groupID : SV_GroupID,
    uint groupThreadID : SV_GroupIndex
) {
    // 1. Thread 0 loads precomputed planes & camera position once for the whole warp
    if (groupThreadID == 0) {
        if (pushConstants.cullingParamsAddress != 0) {
            GpuCullingParams* params = (GpuCullingParams*)pushConstants.cullingParamsAddress;
            for (int i = 0; i < 6; ++i) {
                s_planes[i] = params.frustumPlanes[i];
            }
            s_cullingCameraPos = params.cameraPos.xyz;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint meshletID = groupID.x * 32 + groupThreadID;
    bool isVisible = false;

    if (meshletID < pushConstants.totalMeshlets) {
        // 2. Fetch Meshlet Bounds via 64-bit BDA
        MeshletBounds* boundsArray = (MeshletBounds*)pushConstants.meshletBoundsAddress;
        MeshletBounds b = boundsArray[meshletID];

        // 3. Frustum Culling
        bool frustumVisible = true;
        if ((pushConstants.cullingFlags & 1u) != 0) {
            float4 planes[6];
            for (int i = 0; i < 6; ++i) planes[i] = s_planes[i];
            frustumVisible = IsFrustumVisible(b.center, b.radius, planes);
        }

        // 4. Backface Cone Culling in world space
        bool coneVisible = true;
        if ((pushConstants.cullingFlags & 2u) != 0 && frustumVisible && b.coneCutoff < 1.0) {
            float3 worldAxis = mul((float3x3)pushConstants.modelMatrix, b.coneAxis);
            float axisLen = length(worldAxis);
            if (axisLen > 0.0001) {
                worldAxis /= axisLen;
                float3 worldCenter = mul(pushConstants.modelMatrix, float4(b.center, 1.0)).xyz;
                coneVisible = IsConeVisible(worldCenter, b.radius, worldAxis, b.coneCutoff, s_cullingCameraPos);
            }
        }

        isVisible = frustumVisible && coneVisible;
    }

    // 5. Warp-Level Hardware Compaction (Zero atomics, Zero memory stalls)
    uint visibleCount = WaveActiveCountBits(isVisible);
    uint localIndex = WavePrefixCountBits(isVisible);

    if (isVisible) {
        s_payload.meshletIndices[localIndex] = meshletID;
    }

    // Thread 0 accumulates visible count for live telemetry
    if (groupThreadID == 0 && pushConstants.cullingOutputAddress != 0 && visibleCount > 0) {
        GpuCullingOutputs* outPtr = (GpuCullingOutputs*)pushConstants.cullingOutputAddress;
        InterlockedAdd(outPtr.visibleMeshlets, visibleCount);
    }

    // 6. Emit Task: Runs Mesh Shader ONLY for visible meshlets
    DispatchMesh(visibleCount, 1, 1, s_payload);
}
