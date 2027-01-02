// VanPrismX - World-Space Spatial Hash Grid Radiance Cache (SHaRC, 32 MiB = 2^20 x 32 B cells)
// Ref: NVIDIA RTXGI / SHaRC (Spatial Hash Radiance Cache, 2023-2026);
//      Binder, Fricke & Keller, "Massively Parallel Path Space Filtering" (2019).
module spatial_hash_grid;

import common.gpu_types;

public static const uint  k_HashGridCapacity   = 1u << 20; // 1,048,576 cells = 32 MiB
public static const uint  k_HashGridMask       = k_HashGridCapacity - 1u;
public static const uint  k_HashGridProbeCount = 8u;
public static const float k_HashGridFixedScale = 256.0;
public static const uint  k_HashGridMaxSamplesPerFrame = 2048u; // Prevents uint32 fixed-point overflow & L2 contention

public uint ComputeHashGridLevel(float camDist, float minCellSize) {
    float safeMin = max(minCellSize, 1e-4);
    float targetSize = max(camDist * 0.03, safeMin);
    float levelF = floor(log2(targetSize / safeMin));
    return uint(clamp(levelF, 0.0, 15.0));
}

public float ComputeHashGridCellSize(uint level, float minCellSize) {
    return max(minCellSize, 1e-4) * float(1u << min(level, 15u));
}

public uint EncodeOctNormalBin4x4(float3 n) {
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    float2 p = n.xy / max(l1, 1e-7);
    if (n.z < 0.0) {
        float2 s = float2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
        p = (1.0 - abs(p.yx)) * s;
    }
    float2 uv = clamp(p * 0.5 + 0.5, float2(0.0), float2(0.9999));
    uint bx = uint(uv.x * 4.0) & 3u;
    uint by = uint(uv.y * 4.0) & 3u;
    return bx | (by << 2u);
}

uint64_t MixHash64(uint64_t x) {
    x ^= x >> 30u;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27u;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31u;
    return x;
}

public void ComputeHashGridKeyAndSlot(
    float3 worldPos,
    float3 normal,
    float3 cameraPos,
    float minCellSize,
    out uint outKeyLo,
    out uint outKeyHi,
    out uint outBaseSlot
) {
    float camDist = length(worldPos - cameraPos);
    uint level = ComputeHashGridLevel(camDist, minCellSize);
    float cellSize = ComputeHashGridCellSize(level, minCellSize);

    int3 g = int3(floor(worldPos / cellSize));
    uint normalBin = EncodeOctNormalBin4x4(normal);

    uint64_t h = MixHash64(uint64_t(uint(g.x)));
    h = MixHash64(h ^ (uint64_t(uint(g.y)) * 0x9e3779b97f4a7c15ULL));
    h = MixHash64(h ^ (uint64_t(uint(g.z)) * 0x517cc1b727220a95ULL));
    h = MixHash64(h ^ ((uint64_t(level) << 4u) | uint64_t(normalBin)));
    h |= 1ULL; // Bit 0 forced to 1 so keyLo == 0 unambiguously means empty slot

    outKeyLo = uint(h & 0xFFFFFFFFULL);
    outKeyHi = uint((h >> 32u) & 0xFFFFFFFFULL);
    outBaseSlot = uint(h >> 12u) & k_HashGridMask;
}

// Read-only 8-slot linear probe into previous frame's resolved SHaRC EMA radiance cache.
public bool QueryHashGridReadOnly(
    GpuHashGridResolvedCell* resolvedGrid,
    float3 worldPos,
    float3 normal,
    float3 cameraPos,
    float minCellSize,
    out float3 outRadiance
) {
    outRadiance = float3(0.0);
    if (resolvedGrid == nullptr) {
        return false;
    }

    uint keyLo;
    uint keyHi;
    uint baseSlot;
    ComputeHashGridKeyAndSlot(worldPos, normal, cameraPos, minCellSize, keyLo, keyHi, baseSlot);

    // Scan all 8 contiguous slots (2 cache lines) without early-out on keyLo == 0 so eviction never breaks probe chains.
    // Single 32-bit atomic keyLo (bit 0 = 1) + 20-bit baseSlot provides 51-bit effective key entropy with zero torn-key races.
    [unroll]
    for (uint probe = 0u; probe < k_HashGridProbeCount; ++probe) {
        uint slot = (baseSlot + probe) & k_HashGridMask;
        GpuHashGridResolvedCell cell = resolvedGrid[slot];
        if (cell.keyLo == keyLo) {
            if (cell.sampleCount > 0u) {
                outRadiance = cell.radiance;
                return true;
            }
            return false;
        }
    }
    return false;
}

// Lock-free 32-bit atomic insertion & fixed-point radiance accumulation into current frame's Hash Grid.
public void AccumulateHashGrid(
    GpuHashGridAccumCell* accumGrid,
    float3 worldPos,
    float3 normal,
    float3 cameraPos,
    float minCellSize,
    float3 outgoingRadiance,
    uint frameIndex
) {
    if (accumGrid == nullptr) {
        return;
    }
    if (any(isnan(outgoingRadiance)) || any(isinf(outgoingRadiance))) {
        return;
    }

    uint keyLo;
    uint keyHi;
    uint baseSlot;
    ComputeHashGridKeyAndSlot(worldPos, normal, cameraPos, minCellSize, keyLo, keyHi, baseSlot);

    // Clamp to 128.0 * 256.0 = 32,768 max per sample; with <= 2048 samples/frame, max sum is 67M << 2^32.
    float3 clamped = clamp(outgoingRadiance, float3(0.0), float3(128.0));
    uint qR = uint(clamped.r * k_HashGridFixedScale);
    uint qG = uint(clamped.g * k_HashGridFixedScale);
    uint qB = uint(clamped.b * k_HashGridFixedScale);

    [unroll]
    for (uint probe = 0u; probe < k_HashGridProbeCount; ++probe) {
        uint slot = (baseSlot + probe) & k_HashGridMask;
        uint prevKeyLo = 0u;
        InterlockedCompareExchange(accumGrid[slot].keyLo, 0u, keyLo, prevKeyLo);
        if (prevKeyLo == 0u || prevKeyLo == keyLo) {
            if (accumGrid[slot].sampleCount >= k_HashGridMaxSamplesPerFrame) {
                return;
            }
            InterlockedAdd(accumGrid[slot].accumR, qR);
            InterlockedAdd(accumGrid[slot].accumG, qG);
            InterlockedAdd(accumGrid[slot].accumB, qB);
            InterlockedAdd(accumGrid[slot].sampleCount, 1u);
            accumGrid[slot].lastUsedFrame = frameIndex;
            return;
        }
    }
}

// Hash-colored visualization of world-space voxel cells for ImGui Debug Mode 13.
public float3 HashGridCellDebugColor(float3 worldPos, float3 normal, float3 cameraPos, float minCellSize) {
    uint keyLo;
    uint keyHi;
    uint baseSlot;
    ComputeHashGridKeyAndSlot(worldPos, normal, cameraPos, minCellSize, keyLo, keyHi, baseSlot);
    uint h = keyLo ^ keyHi;
    return float3(
        float((h) & 0xFFu) / 255.0,
        float((h >> 8u) & 0xFFu) / 255.0,
        float((h >> 16u) & 0xFFu) / 255.0
    );
}
