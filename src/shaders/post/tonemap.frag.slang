// VanPrismX - Exposure + Tone Mapping Fragment Shader (Khronos PBR Neutral / AgX / ACES)
import common.tonemap;

struct ToneMapPushConstants {
    float exposureEV;
    uint toneMapMode;
    uint applyManualSrgb;
    uint _pad;
};

[[vk::push_constant]]
ToneMapPushConstants pushConstants;

[[vk::binding(0, 0)]]
Texture2D<float4> hdrInputTexture;

[[vk::binding(1, 0)]]
SamplerState linearClampSampler;

struct FullscreenInput {
    float2 uv : TEXCOORD0;
};

[shader("fragment")]
float4 main(FullscreenInput input) : SV_Target0 {
    float3 hdr = hdrInputTexture.SampleLevel(linearClampSampler, input.uv, 0.0).rgb;
    hdr = max(hdr, float3(0.0)) * exp2(pushConstants.exposureEV);

    float3 ldr;
    if (pushConstants.toneMapMode == 1u) {
        ldr = ToneMapAgX(hdr);
    } else if (pushConstants.toneMapMode == 2u) {
        ldr = ToneMapACES(hdr);
    } else {
        ldr = ToneMapPBRNeutral(hdr);
    }

    if (pushConstants.applyManualSrgb != 0u) {
        ldr = LinearToSrgb(ldr);
    }
    return float4(saturate(ldr), 1.0);
}
