struct TaskPayload {
    uint meshletIndices[32];
};

struct MeshVertex {
    float3 position;
    float2 uv;
    float3 normal;
};

struct Meshlet {
    uint vertexOffset;
    uint triangleOffset;
    uint vertexCount;
    uint triangleCount;
};

struct MeshletPushConstants {
    // 1. Matrices (128 bytes)
    float4x4 modelViewProjection; // Clip space
    float4x4 modelMatrix;         // World space

    // 2. 64-bit BDA Pointers (56 bytes)
    uint64_t vertexBufferAddress;
    uint64_t meshletBufferAddress;
    uint64_t meshletVerticesAddress;
    uint64_t meshletTrianglesAddress;
    uint64_t meshletBoundsAddress;
    uint64_t cullingParamsAddress;
    uint64_t cullingOutputAddress;

    // 3. Scene & Culling Metadata (28 bytes)
    float time;
    uint  totalMeshlets;
    uint  instanceID;
    uint  materialID;
    uint  cullingFlags;
    uint  _pad;
};

[[vk::push_constant]] MeshletPushConstants pushConstants;

struct VertexOutput {
    float4 position : SV_Position;
    float3 normal   : NORMAL;
    float2 uv       : TEXCOORD0;
    float3 color    : COLOR0;
};

// Distinct pseudo-random color per meshlet index for visual cluster debugging
float3 GetMeshletDebugColor(uint id) {
    uint hash = id * 747796405u + 2891336453u;
    hash = ((hash >> ((hash >> 28u) + 4u)) ^ hash) * 277803737u;
    hash = (hash >> 22u) ^ hash;
    return float3(
        float((hash >> 0) & 0xFF) / 255.0,
        float((hash >> 8) & 0xFF) / 255.0,
        float((hash >> 16) & 0xFF) / 255.0
    );
}

[outputtopology("triangle")]
[numthreads(32, 1, 1)] // 1 Warp per Meshlet
[shader("mesh")]
void main(
    in uint groupID: SV_GroupID,
    in uint threadID: SV_GroupThreadID,
    in payload TaskPayload payload, // Receives compacted visible meshlet IDs from Task Shader
    out vertices VertexOutput vertices[64],
    out indices uint3 triangles[126]
) {
    //if (groupID >= pushConstants.totalMeshlets) return;
    uint meshletID = payload.meshletIndices[groupID];

    // 1. Fetch Meshlet Descriptor via BDA
    Meshlet* meshlets = (Meshlet*)pushConstants.meshletBufferAddress;
    Meshlet meshlet = meshlets[meshletID];

    SetMeshOutputCounts(meshlet.vertexCount, meshlet.triangleCount);

    MeshVertex* globalVertices = (MeshVertex*)pushConstants.vertexBufferAddress;
    uint* meshletVertices = (uint*)pushConstants.meshletVerticesAddress;
    uint8_t* meshletTriangles = (uint8_t*)pushConstants.meshletTrianglesAddress;

    float3 clusterColor = GetMeshletDebugColor(meshletID);

    // 2. Parallel Vertex Transformation (32 threads process up to 64 vertices)
    for (uint i = threadID; i < meshlet.vertexCount; i += 32) {
        uint globalIndex = meshletVertices[meshlet.vertexOffset + i];
        MeshVertex v = globalVertices[globalIndex];

        vertices[i].position = mul(pushConstants.modelViewProjection, float4(v.position, 1.0));
        float3 worldNormal = mul((float3x3)pushConstants.modelMatrix, v.normal);
        vertices[i].normal = normalize(worldNormal);
        vertices[i].uv = v.uv;
        vertices[i].color = clusterColor; // Visual debug color
    }

    // 3. Parallel Primitive Index Assembly (32 threads process up to 126 triangles)
    for (uint i = threadID; i < meshlet.triangleCount; i += 32) {
        uint triOffset = meshlet.triangleOffset + i * 3;
        uint i0 = uint(meshletTriangles[triOffset + 0]);
        uint i1 = uint(meshletTriangles[triOffset + 1]);
        uint i2 = uint(meshletTriangles[triOffset + 2]);

        triangles[i] = uint3(i0, i1, i2);
    }
}
