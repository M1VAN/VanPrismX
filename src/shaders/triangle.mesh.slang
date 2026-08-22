struct VertexOutput {
    float4 position : SV_Position;
    float3 color : COLOR0;
};

// 1 Workgroup emitting 1 triangle (3 vertices, 1 primitive index)
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(
    in uint3 dispatchThreadID: SV_DispatchThreadID,
    out vertices VertexOutput vertices[3],
    out indices uint3 triangles[1]
) {
    // Specify number of output vertices & primitives
    SetMeshOutputCounts(3, 1);

    // Vertex 0: Top (Red)
    vertices[0].position = float4(0.0f, -0.5f, 0.0f, 1.0f);
    vertices[0].color = float3(1.0f, 0.0f, 0.0f);

    // Vertex 1: Bottom Right (Green)
    vertices[1].position = float4(0.5f, 0.5f, 0.0f, 1.0f);
    vertices[1].color = float3(0.0f, 1.0f, 0.0f);

    // Vertex 2: Bottom Left (Blue)
    vertices[2].position = float4(-0.5f, 0.5f, 0.0f, 1.0f);
    vertices[2].color = float3(0.0f, 0.0f, 1.0f);

    // Primitive connectivity
    triangles[0] = uint3(0, 1, 2);
}
