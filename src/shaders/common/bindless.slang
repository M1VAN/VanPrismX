module bindless;

public static const uint k_SamplerLinearRepeatAniso16 = 0u;
public static const uint k_SamplerLinearClampAniso16  = 1u;
public static const uint k_SamplerLinearMirrorAniso16 = 2u;
public static const uint k_SamplerNearestRepeat       = 3u;
public static const uint k_SamplerLinearClampNoMips   = 4u;
public static const uint k_SamplerMinReductionClamp   = 5u;

public static const uint k_FallbackWhiteSrgb   = 0u;
public static const uint k_FallbackNormalUnorm = 1u;
public static const uint k_FallbackOrmUnorm    = 2u;
public static const uint k_FallbackBlackSrgb   = 3u;
public static const uint k_FallbackErrorCheck  = 4u;

// Global BindlessHeap Set 0 (matches src/rhi/pipeline/bindless_heap.cpp)
[[vk::binding(0, 0)]]
public Texture2D<float4> g_textures[];

[[vk::binding(1, 0)]]
public SamplerState g_samplers[16];

[[vk::binding(2, 0)]]
public TextureCube<float4> g_cubemaps[];

public float4 SampleBindless2DGrad(uint texIdx, uint sampIdx, float2 uv, float2 ddx, float2 ddy) {
    return g_textures[NonUniformResourceIndex(texIdx)].SampleGrad(
        g_samplers[NonUniformResourceIndex(sampIdx)], uv, ddx, ddy
    );
}

public float4 SampleBindless2DLevel(uint texIdx, uint sampIdx, float2 uv, float lod) {
    return g_textures[NonUniformResourceIndex(texIdx)].SampleLevel(
        g_samplers[NonUniformResourceIndex(sampIdx)], uv, lod
    );
}

public float4 SampleBindless2D(uint texIdx, uint sampIdx, float2 uv) {
    return g_textures[NonUniformResourceIndex(texIdx)].Sample(
        g_samplers[NonUniformResourceIndex(sampIdx)], uv
    );
}

public float2 GetBindlessTextureSize(uint texIdx) {
    uint w = 1u;
    uint h = 1u;
    g_textures[NonUniformResourceIndex(texIdx)].GetDimensions(w, h);
    return float2(float(w), float(h));
}
