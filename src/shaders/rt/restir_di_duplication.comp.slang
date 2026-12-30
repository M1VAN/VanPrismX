// VanPrismX - ReSTIR DI Stage 3: LDS-Tiled 17x17 Seed Duplication Density Map (R8_UNORM)
// Reads prior frame's R32_UINT seed buffer into a 24x24 groupshared tile (2.25 KiB LDS, ~9 global loads/thread
// instead of 289) and writes duplication density D = matchingNeighbors / 288.0.
// Ref: Kettunen et al. (NVIDIA Research 2026), Section 5 (Adaptive Duplication Cap).

struct RestirDuplicationPushConstants {
    uint2 screenExtent;
};

[[vk::push_constant]]
RestirDuplicationPushConstants pc;

[[vk::binding(0, 0)]]
Texture2D<uint> prevSeedTexture;

[[vk::binding(1, 0)]]
RWTexture2D<float> outDuplicationTexture;

static const int k_TileCore = 8;
static const int k_Apron    = 8;
static const int k_SharedW  = k_TileCore + 2 * k_Apron; // 24

groupshared uint s_seeds[k_SharedW][k_SharedW];

[shader("compute")]
[numthreads(8, 8, 1)]
void main(
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uint3 groupThreadID : SV_GroupThreadID,
    uint3 groupID : SV_GroupID
) {
    int2 tileOrigin = int2(groupID.xy) * k_TileCore - int2(k_Apron, k_Apron);
    int2 maxCoord   = int2(pc.screenExtent) - int2(1, 1);

    // Cooperative load of 24x24 tile (576 texels across 64 threads = 9 loads/thread)
    uint flatTid = groupThreadID.y * uint(k_TileCore) + groupThreadID.x;
    for (uint i = flatTid; i < uint(k_SharedW * k_SharedW); i += 64u) {
        int sx = int(i % uint(k_SharedW));
        int sy = int(i / uint(k_SharedW));
        int2 srcCoord = tileOrigin + int2(sx, sy);
        if (srcCoord.x >= 0 && srcCoord.y >= 0 && srcCoord.x <= maxCoord.x && srcCoord.y <= maxCoord.y) {
            s_seeds[sy][sx] = prevSeedTexture.Load(int3(srcCoord, 0));
        } else {
            s_seeds[sy][sx] = 0u;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    uint2 pixelCoord = dispatchThreadID.xy;
    if (pixelCoord.x >= pc.screenExtent.x || pixelCoord.y >= pc.screenExtent.y) {
        return;
    }

    int cx = int(groupThreadID.x) + k_Apron;
    int cy = int(groupThreadID.y) + k_Apron;
    uint centerSeed = s_seeds[cy][cx];
    if (centerSeed == 0u) {
        outDuplicationTexture[pixelCoord] = 0.0;
        return;
    }

    uint matches = 0u;
    for (int dy = -k_Apron; dy <= k_Apron; ++dy) {
        for (int dx = -k_Apron; dx <= k_Apron; ++dx) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            if (s_seeds[cy + dy][cx + dx] == centerSeed) {
                ++matches;
            }
        }
    }

    outDuplicationTexture[pixelCoord] = float(matches) * (1.0 / 288.0);
}
