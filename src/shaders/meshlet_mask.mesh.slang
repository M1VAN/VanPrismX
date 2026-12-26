// VanPrismX - Alpha-Mask Visibility Pass Direct Mesh Shader (Position + UV Fetch for Cutout Foliage)
import common.gpu_types;

[[vk::push_constant]]
MeshletPushConstants pushConstants;

struct MaskVertexOutput {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
    nointerpolation uint meshletID     : TEXCOORD1;
    nointerpolation uint materialIndex : TEXCOORD2;
};

struct PrimitiveOutput {
    uint primitiveID : SV_PrimitiveID;
};

[outputtopology("triangle")]
[numthreads(32, 1, 1)]
[shader("mesh")]
void main(
    in uint3 groupID : SV_GroupID,
    in uint threadID : SV_GroupThreadID,
    out vertices MaskVertexOutput vertices[64],
    out indices uint3 triangles[126],
    out primitives PrimitiveOutput primitives[126]
) {
    uint* counters = (uint*)pushConstants.cullCountersAddr;
    uint visibleCount = counters[pushConstants.counterSlot];
    uint visibleIdx = groupID.y * k_MaxMeshWorkGroupCountX + groupID.x;
    if (visibleIdx >= visibleCount) {
        SetMeshOutputCounts(0u, 0u);
        return;
    }

    GpuFrameUniforms* frame = (GpuFrameUniforms*)pushConstants.frameUniformsAddr;
    uint baseOffset = (pushConstants.isPhase2 != 0u) ? counters[1u] : 0u;
    uint* visibleIds = (uint*)frame->visibleMaskIdsAddr;
    uint meshletID = WaveReadLaneFirst(visibleIds[baseOffset + visibleIdx]);

    Meshlet* meshlets = (Meshlet*)frame->meshletsAddr;
    Meshlet meshlet = meshlets[meshletID];

    uint vertexCount   = meshlet.GetVertexCount();
    uint triangleCount = meshlet.GetTriangleCount();
    uint materialIndex = meshlet.GetMaterialIndex();

    SetMeshOutputCounts(vertexCount, triangleCount);

    VertexPosition* globalPositions   = (VertexPosition*)frame->vertexPositionsAddr;
    VertexAttribute* globalAttributes = (VertexAttribute*)frame->vertexAttributesAddr;
    uint* meshletVertices = (uint*)frame->meshletVerticesAddr;
    uint* triWords = (uint*)frame->meshletTrianglesAddr;

    uint packedMeshletID = meshletID | ((pushConstants.isPhase2 & 1u) << 31u);

    [unroll]
    for (uint vIter = 0u; vIter < 2u; ++vIter) {
        uint vIdx = threadID + (vIter * 32u);
        if (vIdx < vertexCount) {
            uint globalIndex = meshletVertices[meshlet.vertexOffset + vIdx];
            float3 pos = globalPositions[globalIndex].position;
            vertices[vIdx].position = mul(frame->viewProj, float4(pos, 1.0));
            vertices[vIdx].uv = globalAttributes[globalIndex].uv;
            vertices[vIdx].meshletID = packedMeshletID;
            vertices[vIdx].materialIndex = materialIndex;
        }
    }

    [unroll]
    for (uint tIter = 0u; tIter < 4u; ++tIter) {
        uint batchTriStart = tIter * 32u;
        if (batchTriStart >= triangleCount) {
            break;
        }

        uint batchByteOffset = meshlet.triangleOffset + (batchTriStart * 3u);
        uint baseWordIdx = batchByteOffset >> 2u;
        uint baseByteRem = batchByteOffset & 3u;

        uint remainingTris = min(32u, triangleCount - batchTriStart);
        uint validWords = (baseByteRem + (remainingTris * 3u) + 3u) >> 2u;

        uint loadedWord = (threadID < validWords) ? triWords[baseWordIdx + threadID] : 0u;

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
