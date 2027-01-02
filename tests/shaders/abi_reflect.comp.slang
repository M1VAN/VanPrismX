// Reflection-only compute entry point exposing shared CPU/GPU structs to
// slangc -reflection-json under -fvk-use-scalar-layout (zero runtime cost).
import common.gpu_types;
import common.hdri_sampling;

ConstantBuffer<GpuFrameUniforms> g_frame;
ConstantBuffer<GpuMaterial> g_material;
ConstantBuffer<Meshlet> g_meshlet;
ConstantBuffer<GpuCullCounters> g_cullCounters;
ConstantBuffer<GpuCullingOutputs> g_cullOutputs;
ConstantBuffer<MeshletPushConstants> g_meshletPush;
ConstantBuffer<HdriSplitNode> g_hdriSplitNode;
ConstantBuffer<GpuEmissiveTriangle> g_emissiveTri;
ConstantBuffer<GpuPresampledLight> g_presampledLight;
ConstantBuffer<GpuDiReservoir> g_diReservoir;
ConstantBuffer<GpuHashGridAccumCell> g_hashAccum;
ConstantBuffer<GpuHashGridResolvedCell> g_hashResolved;

[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
    let _f = g_frame.vertexPositionsAddr;
    let _m = g_material.flags;
    let _ml = g_meshlet.flags;
    let _cc = g_cullCounters.phase1VisibleOpaque;
    let _co = g_cullOutputs.phase2Rescued;
    let _mp = g_meshletPush.counterSlot;
    let _hs = g_hdriSplitNode.axis;
    let _et = g_emissiveTri.flux;
    let _pl = g_presampledLight.lightIndex;
    let _dr = g_diReservoir.targetPdf;
    let _ha = g_hashAccum.sampleCount;
    let _hr = g_hashResolved.lastUsedFrame;
}
