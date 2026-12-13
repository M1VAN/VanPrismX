module pbr;

public static const float k_Pi = 3.14159265358979323846;

public struct PbrSurface {
    public float3 albedo;
    public float3 normal;
    public float3 geometricNormal;
    public float3 emissive;
    public float metallic;
    public float roughness;
    public float occlusion;
    public float3 f0;
};

public float3 DecodeNormalMap(float4 texSample, float normalScale, bool isBC5) {
    float2 rawXY = texSample.xy * 2.0 - 1.0;
    float z = isBC5
        ? sqrt(saturate(1.0 - dot(rawXY, rawXY)))
        : (texSample.z * 2.0 - 1.0);
    return normalize(float3(rawXY * normalScale, max(z, 1e-4)));
}

// Tokuyoshi & Kaplanyan (2021) Geometric Specular Anti-Aliasing from analytical normal derivatives
// Returns filtered perceptual roughness (4th root of alpha^2 + kernelRoughness2)
public float ApplyGeometricSpecularAA(float roughness, float3 dNdx, float3 dNdy) {
    float variance = 0.25 * (dot(dNdx, dNdx) + dot(dNdy, dNdy));
    float kernelRoughness2 = min(2.0 * variance, 0.18);
    float alpha = roughness * roughness;
    float filteredAlpha = sqrt(saturate(alpha * alpha + kernelRoughness2));
    return sqrt(filteredAlpha);
}

public float D_GGX(float NdotH, float alpha) {
    float a2 = alpha * alpha;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(k_Pi * denom * denom, 1e-7);
}

// Height-Correlated Smith GGX Visibility term V = G / (4 * NdotL * NdotV)
public float V_SmithGGXCorrelated(float NdotV, float NdotL, float alpha) {
    float a2 = alpha * alpha;
    float lambdaV = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
    float lambdaL = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
    return 0.5 / max(lambdaV + lambdaL, 1e-7);
}

public float3 F_Schlick(float VdotH, float3 f0) {
    float f = pow(saturate(1.0 - VdotH), 5.0);
    return f0 + (1.0 - f0) * f;
}

// Direct light evaluation with Turquin (2019) single+multiple-scattering GGX energy compensation
public float3 EvaluateDirectPBR(
    PbrSurface s,
    float3 V,
    float3 L,
    float3 radiance,
    float2 dfg
) {
    float NdotL = saturate(dot(s.normal, L));
    if (NdotL <= 0.0) {
        return float3(0.0);
    }
    float NdotV = max(dot(s.normal, V), 1e-4);
    float3 H = normalize(V + L);
    float NdotH = saturate(dot(s.normal, H));
    float VdotH = saturate(dot(V, H));

    float alpha = max(s.roughness * s.roughness, 0.002);
    float D = D_GGX(NdotH, alpha);
    float Vis = V_SmithGGXCorrelated(NdotV, NdotL, alpha);
    float3 F = F_Schlick(VdotH, s.f0);

    // Turquin energy compensation scale: 1 + F0 * (1 / (dfg.x + dfg.y) - 1)
    float ess = max(dfg.x + dfg.y, 1e-4);
    float3 energyComp = 1.0 + s.f0 * ((1.0 / ess) - 1.0);
    float3 specular = (D * Vis) * F * energyComp;

    float3 kD = (1.0 - F) * (1.0 - s.metallic);
    float3 diffuse = kD * s.albedo * (1.0 / k_Pi);

    return (diffuse + specular) * radiance * NdotL;
}
