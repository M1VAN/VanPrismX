struct Vertex {
    float4 position;
    float4 color;
};

struct MeshPushConstants {
    uint64_t vertexBufferAddress; // 64-bit Buffer Device Address (BDA)
};

[[vk::push_constant]] MeshPushConstants pushConstants;

struct VertexOutput {
    float4 position : SV_Position;
    float3 color    : COLOR0;
};

// 1 Workgroup emitting 1 triangle (3 vertices, 1 primitive index)
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(
    in uint3 dispatchThreadID: SV_DispatchThreadID,
    out vertices VertexOutput vertices[3],
    out indices uint3 triangles[1]
) {
    SetMeshOutputCounts(3, 1);

    // Dereference 64-bit BDA pointer directly in hardware!
    Vertex* vertexPtr = (Vertex*)pushConstants.vertexBufferAddress;

    for (uint i = 0; i < 3; ++i) {
        Vertex v = vertexPtr[i];
        vertices[i].position = v.position;
        vertices[i].color = v.color.xyz;
    }

    // Primitive connectivity
    triangles[0] = uint3(0, 1, 2);
}
