// VanPrismX - 1-Thread Indirect Draw & Phase 2 Dispatch Finalizer
import common.gpu_types;

struct CullFinalizePushConstants {
    uint64_t cullCountersAddr;
    uint64_t indirectCmdAddr;
    uint64_t phase2DispatchIndirectAddr;
    uint isPhase2;
    uint _pad;
};

[[vk::push_constant]]
CullFinalizePushConstants pushConstants;

void WriteMeshIndirectCmd(uint64_t dstAddr, uint slotIdx, uint visibleCount) {
    uint* out = (uint*)dstAddr;
    uint base = slotIdx * 3u;
    if (visibleCount == 0u) {
        out[base + 0u] = 0u;
        out[base + 1u] = 0u;
        out[base + 2u] = 0u;
    } else {
        out[base + 0u] = min(visibleCount, k_MaxMeshWorkGroupCountX);
        out[base + 1u] = (visibleCount + k_MaxMeshWorkGroupCountX - 1u) / k_MaxMeshWorkGroupCountX;
        out[base + 2u] = 1u;
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
    GpuCullCounters* counters = (GpuCullCounters*)pushConstants.cullCountersAddr;

    if (pushConstants.isPhase2 == 0u) {
        WriteMeshIndirectCmd(pushConstants.indirectCmdAddr, 0u, counters->phase1VisibleOpaque);
        WriteMeshIndirectCmd(pushConstants.indirectCmdAddr, 1u, counters->phase1VisibleMask);

        uint* p2Dispatch = (uint*)pushConstants.phase2DispatchIndirectAddr;
        uint candCount = counters->phase2CandidateCount;
        p2Dispatch[0] = (candCount + 63u) / 64u;
        p2Dispatch[1] = (candCount > 0u) ? 1u : 0u;
        p2Dispatch[2] = (candCount > 0u) ? 1u : 0u;
    } else {
        WriteMeshIndirectCmd(pushConstants.indirectCmdAddr, 2u, counters->phase2VisibleOpaque);
        WriteMeshIndirectCmd(pushConstants.indirectCmdAddr, 3u, counters->phase2VisibleMask);
    }
}
