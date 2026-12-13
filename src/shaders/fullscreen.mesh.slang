// VanPrismX - Mesh-Shader-Exclusive Fullscreen Triangle (Zero Legacy Vertex Assembly)
// Exact Vulkan top-left clip/UV pairing: (-1,-1)->(0,0), (3,-1)->(2,0), (-1,3)->(0,2)

struct FullscreenVertexOutput {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
[shader("mesh")]
void main(
    out vertices FullscreenVertexOutput verts[3],
    out indices uint3 tris[1]
) {
    SetMeshOutputCounts(3u, 1u);

    verts[0].position = float4(-1.0, -1.0, 0.0, 1.0);
    verts[0].uv       = float2( 0.0,  0.0);

    verts[1].position = float4( 3.0, -1.0, 0.0, 1.0);
    verts[1].uv       = float2( 2.0,  0.0);

    verts[2].position = float4(-1.0,  3.0, 0.0, 1.0);
    verts[2].uv       = float2( 0.0,  2.0);

    tris[0] = uint3(0u, 1u, 2u);
}
