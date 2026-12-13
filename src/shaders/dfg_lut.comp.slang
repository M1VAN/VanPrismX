// VanPrismX - Startup 128x128 GGX Split-Sum BRDF DFG LUT Generator (1024 Hammersley samples)
import common.pbr;

[[vk::binding(0, 0)]]
RWTexture2D<float2> outputDfgLut;

float RadicalInverseVdC(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10;
}

float2 Hammersley(uint i, uint n) {
    return float2(float(i) / float(n), RadicalInverseVdC(i));
}

float3 ImportanceSampleGGX(float2 xi, float roughness) {
    float a = roughness * roughness;
    float phi = 2.0 * k_Pi * xi.x;
    float cosTheta = sqrt((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-7));
    float sinTheta = sqrt(saturate(1.0 - cosTheta * cosTheta));
    return float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
}

// Height-correlated Smith G for IBL integration
float G_SmithGGXCorrelatedIBL(float NdotV, float NdotL, float alpha) {
    float a2 = alpha * alpha;
    float ggxV = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
    float ggxL = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
    return (2.0 * NdotL * NdotV) / max(ggxV + ggxL, 1e-7);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint width = 0u;
    uint height = 0u;
    outputDfgLut.GetDimensions(width, height);
    if (dispatchThreadID.x >= width || dispatchThreadID.y >= height) {
        return;
    }

    float NdotV = max((float(dispatchThreadID.x) + 0.5) / float(width), 1e-4);
    float roughness = max((float(dispatchThreadID.y) + 0.5) / float(height), 0.01);
    float alpha = roughness * roughness;

    float3 V = float3(sqrt(saturate(1.0 - NdotV * NdotV)), 0.0, NdotV);

    float A = 0.0;
    float B = 0.0;
    const uint k_SampleCount = 1024u;

    for (uint i = 0u; i < k_SampleCount; ++i) {
        float2 xi = Hammersley(i, k_SampleCount);
        float3 H = ImportanceSampleGGX(xi, roughness);
        float3 L = normalize(2.0 * dot(V, H) * H - V);

        float NdotL = saturate(L.z);
        float NdotH = saturate(H.z);
        float VdotH = saturate(dot(V, H));

        if (NdotL > 0.0) {
            float G = G_SmithGGXCorrelatedIBL(NdotV, NdotL, alpha);
            float G_Vis = (G * VdotH) / max(NdotH * NdotV, 1e-7);
            float Fc = pow(1.0 - VdotH, 5.0);

            A += (1.0 - Fc) * G_Vis;
            B += Fc * G_Vis;
        }
    }

    outputDfgLut[dispatchThreadID.xy] = float2(A, B) / float(k_SampleCount);
}
