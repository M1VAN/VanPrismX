// VanPrismX - Reverse-Z Hi-Z 2x2 MIN Downsample (POT Mip N-1 -> Mip N)

struct HiZDownsamplePush {
    uint2 srcExtent;
    uint2 dstExtent;
};

[[vk::push_constant]]
HiZDownsamplePush pushConstants;

[[vk::binding(0, 0)]]
Texture2D<float> g_srcMip;

[[vk::binding(1, 0)]]
[[vk::image_format("r32f")]]
RWTexture2D<float> g_dstMip;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 dstCoord = dispatchThreadID.xy;
    if (dstCoord.x >= pushConstants.dstExtent.x || dstCoord.y >= pushConstants.dstExtent.y) {
        return;
    }

    int2 maxSrc = int2(pushConstants.srcExtent) - int2(1, 1);
    int2 baseCoord = int2(dstCoord * 2u);

    // Clamp to maxSrc to handle 1D tail mips cleanly (e.g. 2x1 -> 1x1 or 1x2 -> 1x1)
    int2 c00 = min(baseCoord + int2(0, 0), maxSrc);
    int2 c10 = min(baseCoord + int2(1, 0), maxSrc);
    int2 c01 = min(baseCoord + int2(0, 1), maxSrc);
    int2 c11 = min(baseCoord + int2(1, 1), maxSrc);

    float d00 = g_srcMip.Load(int3(c00, 0));
    float d10 = g_srcMip.Load(int3(c10, 0));
    float d01 = g_srcMip.Load(int3(c01, 0));
    float d11 = g_srcMip.Load(int3(c11, 0));

    g_dstMip[dstCoord] = min(min(d00, d10), min(d01, d11));
}
