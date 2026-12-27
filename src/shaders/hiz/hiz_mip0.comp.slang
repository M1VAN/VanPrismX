// VanPrismX - Reverse-Z Hi-Z Mip 0 Reduction (NPOT Screen Depth -> Floor-POT Mip 0)
// Computes exact conservative integer box [x0..x1] x [y0..y1] matching tests/unit/test_hiz_math.cpp.

struct HiZMip0Push {
    uint2 srcExtent;
    uint2 dstExtent;
};

[[vk::push_constant]]
HiZMip0Push pushConstants;

[[vk::binding(0, 0)]]
Texture2D<float> g_depthSrc;

[[vk::binding(1, 0)]]
[[vk::image_format("r32f")]]
RWTexture2D<float> g_hizMip0;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 dstCoord = dispatchThreadID.xy;
    if (dstCoord.x >= pushConstants.dstExtent.x || dstCoord.y >= pushConstants.dstExtent.y) {
        return;
    }

    uint2 srcExt = pushConstants.srcExtent;
    uint2 dstExt = pushConstants.dstExtent;

    // Conservative integer footprint covering every source depth pixel with zero gaps (max 3x3).
    // dstExt is guaranteed Floor-POT (2^k), so shifting by firstbithigh avoids emulated 32-bit UDIV.
    uint shiftX = firstbithigh(dstExt.x);
    uint shiftY = firstbithigh(dstExt.y);
    uint x0 = (dstCoord.x * srcExt.x) >> shiftX;
    uint x1 = min(srcExt.x - 1u, (((dstCoord.x + 1u) * srcExt.x + dstExt.x - 1u) >> shiftX) - 1u);
    uint y0 = (dstCoord.y * srcExt.y) >> shiftY;
    uint y1 = min(srcExt.y - 1u, (((dstCoord.y + 1u) * srcExt.y + dstExt.y - 1u) >> shiftY) - 1u);

    // Reverse-Z: 1.0 = near, 0.0 = far/sky -> MIN yields the farthest (most conservative) depth
    float minDepth = 1.0;
    for (uint y = y0; y <= y1; ++y) {
        for (uint x = x0; x <= x1; ++x) {
            minDepth = min(minDepth, g_depthSrc.Load(int3(int(x), int(y), 0)));
        }
    }

    g_hizMip0[dstCoord] = minDepth;
}
