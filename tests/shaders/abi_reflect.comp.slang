// Reflection-only compute entry point exposing shared CPU/GPU structs to
// slangc -reflection-json under -fvk-use-scalar-layout (zero runtime cost).
import common.gpu_types;

ConstantBuffer<GpuFrameUniforms> g_frame;
ConstantBuffer<GpuMaterial> g_material;
ConstantBuffer<Meshlet> g_meshlet;

[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
    let _f = g_frame.vertexPositionsAddr;
    let _m = g_material.flags;
    let _ml = g_meshlet.flags;
}
