struct TaskPayload {
    uint meshletIndices[32];
};

struct VertexPosition {
    float3 position;
};

struct Meshlet {
    uint vertexOffset;
    uint triangleOffset;
    uint packedCountsAndMaterial; // [vertexCount:8 | triangleCount:8 | materialIndex:16]
    uint flags;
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

    // 3. Scene & Culling Metadata (24 bytes)
    float time;
    uint  totalMeshlets;
    uint  instanceID;
    uint  materialID;
    uint  cullingFlags;
    uint  _pad;
};

[[vk::push_constant]]
MeshletPushConstants pushConstants;

// Position-only VertexOutput enables hardware fast-path
struct VertexOutput {
    float4 position : SV_Position;
    nointerpolation uint meshletID : TEXCOORD0;
};

// Both IDs stored per-primitive (no per-vertex duplication in ISBE)
struct PrimitiveOutput {
    uint primitiveID : SV_PrimitiveID;
};

[outputtopology("triangle")]
[numthreads(32, 1, 1)] // 1 Warp per Meshlet
[shader("mesh")]
void main(
    in uint groupID  : SV_GroupID,
    in uint threadID : SV_GroupThreadID,
    in payload TaskPayload payload,
    out vertices VertexOutput vertices[64],
    out indices uint3 triangles[126],
    out primitives PrimitiveOutput primitives[126]
) {
    // 1. Fetch Meshlet Descriptor into Uniform Registers (UDP)
    uint meshletID = WaveReadLaneFirst(payload.meshletIndices[groupID]);
    Meshlet* meshlets = (Meshlet*)pushConstants.meshletBufferAddress;
    Meshlet meshlet = meshlets[meshletID];

    uint vertexCount   = meshlet.packedCountsAndMaterial & 0xFFu;
    uint triangleCount = (meshlet.packedCountsAndMaterial >> 8u) & 0xFFu;

    SetMeshOutputCounts(vertexCount, triangleCount);

    VertexPosition* globalPositions = (VertexPosition*)pushConstants.vertexBufferAddress;
    uint* meshletVertices = (uint*)pushConstants.meshletVerticesAddress;
    uint* triWords = (uint*)pushConstants.meshletTrianglesAddress;

    // 2. Unrolled Vertex Loop (2 iterations -> static immediate ISBE.W offsets)
    [unroll]
    for (uint vIter = 0u; vIter < 2u; ++vIter) {
        uint vIdx = threadID + (vIter * 32u);
        if (vIdx < vertexCount) {
            uint globalIndex = meshletVertices[meshlet.vertexOffset + vIdx];
            float3 pos = globalPositions[globalIndex].position;
            vertices[vIdx].position = mul(pushConstants.modelViewProjection, float4(pos, 1.0));
            vertices[vIdx].meshletID = meshletID;
        }
    }

    // 3. Unrolled Triangle Loop with Coalesced 32-Bit Warp Load + SHFL.IDX
    [unroll]
    for (uint tIter = 0u; tIter < 4u; ++tIter) {
        uint batchTriStart = tIter * 32u;
        // Warp-uniform early exit when meshlet has fewer than 32/64/96 triangles
        if (batchTriStart >= triangleCount) {
            break;
        }

        uint batchByteOffset = meshlet.triangleOffset + (batchTriStart * 3u);
        uint baseWordIdx = batchByteOffset >> 2u;
        uint baseByteRem = batchByteOffset & 3u;

        // Exact number of 32-bit words spanned by valid triangles in this batch (max 25)
        uint remainingTris = min(32u, triangleCount - batchTriStart);
        uint validWords = (baseByteRem + (remainingTris * 3u) + 3u) >> 2u;

        // Single coalesced LDG.E.U32 across active lanes (prevents OOB reads on final meshlet)
        uint loadedWord = (threadID < validWords) ? triWords[baseWordIdx + threadID] : 0u;

        // Reconstruct 3-byte triangle per lane via register shuffle (WaveReadLaneAt -> SHFL.IDX)
        uint localByte = baseByteRem + (threadID * 3u);
        uint wordLane  = localByte >> 2u;
        uint byteShift = (localByte & 3u) << 3u;

        uint wLo = WaveReadLaneAt(loadedWord, wordLane);
        uint wHi = WaveReadLaneAt(loadedWord, wordLane + 1u);
        uint packedTri = (byteShift == 0u) ? wLo : ((wLo >> byteShift) | (wHi << (32u - byteShift)));

        uint triIdx = batchTriStart + threadID;
        if (triIdx < triangleCount) {
            triangles[triIdx] = uint3(
                packedTri & 0xFFu,
                (packedTri >> 8u) & 0xFFu,
                (packedTri >> 16u) & 0xFFu
            );
            primitives[triIdx].primitiveID = triIdx;
        }
    }
}
