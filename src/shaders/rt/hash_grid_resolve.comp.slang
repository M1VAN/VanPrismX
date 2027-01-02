// VanPrismX - SHaRC Spatial Hash Grid Resolve & Eviction Compute Pass
// Normalizes fixed-point accumulated radiance, blends with previous resolved EMA (alpha = 0.08),
// resets accum cell in-place (saving a separate vkCmdFillBuffer), and evicts stale cells (> 60 frames).
// Ref: NVIDIA RTXGI / SHaRC (Spatial Hash Radiance Cache, 2023-2026).
import common.gpu_types;
import common.spatial_hash_grid;

struct HashGridResolvePushConstants {
    uint64_t hashGridAccumAddr;
    uint64_t hashGridResolvedAddr;
    uint frameIndex;
    uint capacity;
};

[[vk::push_constant]]
HashGridResolvePushConstants pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint slot = dispatchThreadID.x;
    if (slot >= pc.capacity) {
        return;
    }

    GpuHashGridAccumCell* accumGrid       = (GpuHashGridAccumCell*)pc.hashGridAccumAddr;
    GpuHashGridResolvedCell* resolvedGrid = (GpuHashGridResolvedCell*)pc.hashGridResolvedAddr;

    GpuHashGridAccumCell acc = accumGrid[slot];
    GpuHashGridResolvedCell res = resolvedGrid[slot];

    if (acc.keyLo != 0u && acc.sampleCount > 0u) {
        float invScale = 1.0 / (float(acc.sampleCount) * k_HashGridFixedScale);
        float3 currRad = float3(float(acc.accumR), float(acc.accumG), float(acc.accumB)) * invScale;

        bool sameCell = (res.keyLo == acc.keyLo && res.sampleCount > 0u);
        if (sameCell) {
            uint newSamples = min(res.sampleCount + acc.sampleCount, 1024u);
            float alpha = max(0.08, float(acc.sampleCount) / float(newSamples));
            res.radiance      = lerp(res.radiance, currRad, alpha);
            res.sampleCount   = newSamples;
            res.lastUsedFrame = pc.frameIndex;
        } else {
            res.keyLo         = acc.keyLo;
            res.keyHi         = 0u;
            res.radiance      = currRad;
            res.sampleCount   = acc.sampleCount;
            res.lastUsedFrame = pc.frameIndex;
        }

        // Reset accum counters in-place for next frame (keeps keyLo for fast hash hit until evicted).
        accumGrid[slot].accumR      = 0u;
        accumGrid[slot].accumG      = 0u;
        accumGrid[slot].accumB      = 0u;
        accumGrid[slot].sampleCount = 0u;
        resolvedGrid[slot]          = res;
    } else if (res.keyLo != 0u && (pc.frameIndex - res.lastUsedFrame) > 60u) {
        // Evict stale cell after 60 frames without hits.
        res.keyLo         = 0u;
        res.keyHi         = 0u;
        res.radiance      = float3(0.0);
        res.sampleCount   = 0u;
        res.lastUsedFrame = 0u;

        accumGrid[slot].keyLo       = 0u;
        accumGrid[slot].keyHi       = 0u;
        accumGrid[slot].accumR      = 0u;
        accumGrid[slot].accumG      = 0u;
        accumGrid[slot].accumB      = 0u;
        accumGrid[slot].sampleCount = 0u;
        resolvedGrid[slot]          = res;
    }
}
