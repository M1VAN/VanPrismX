module ibl;

import common.pbr;

// Procedural hemisphere sky fallback (energy-conserving analytical sky + ground bounce)
public float3 EvaluateProceduralSky(float3 dir, float3 sunDir, float3 sunColor, float skyIntensity) {
    float up = saturate(dir.y);
    float down = saturate(-dir.y);
    float3 zenith  = float3(0.18, 0.34, 0.68);
    float3 horizon = float3(0.62, 0.72, 0.85);
    float3 ground  = float3(0.14, 0.13, 0.12);

    float3 sky = lerp(horizon, zenith, pow(up, 0.6));
    sky = lerp(sky, ground, pow(down, 0.5));

    // Subtle soft sun halo for reflections
    float sunCos = saturate(dot(dir, sunDir));
    sky += sunColor * (pow(sunCos, 64.0) * 0.5);
    return sky * skyIntensity;
}

// Roughness-convolved analytical hemisphere approximation when no prefiltered env cubemap is bound
public float3 EvaluateProceduralPrefilteredEnv(float3 R, float roughness, float3 sunDir, float3 sunColor, float skyIntensity) {
    float3 sharp = EvaluateProceduralSky(R, sunDir, sunColor, skyIntensity);
    float3 avgHemisphere = lerp(float3(0.14, 0.13, 0.12), float3(0.36, 0.48, 0.72), R.y * 0.5 + 0.5) * skyIntensity;
    return lerp(sharp, avgHemisphere, saturate(roughness * roughness));
}

// Lagarde (2014) specular occlusion from AO and roughness
public float ComputeSpecularOcclusion(float NdotV, float ao, float roughness) {
    return saturate(pow(NdotV + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao);
}

// Exact Fdez-Aguera (2019) Multi-Scattering Split-Sum IBL (White-Furnace energy conserving)
public float3 EvaluateSplitSumIBL(
    PbrSurface s,
    float3 V,
    float2 dfg,
    float3 irradiance,
    float3 prefilteredSpec
) {
    float NdotV = max(dot(s.normal, V), 1e-4);

    // Single-scattering directional albedo
    float3 F_ss = s.f0 * dfg.x + dfg.y;
    float E_ss = dfg.x + dfg.y;
    float E_ms = saturate(1.0 - E_ss);

    // Average Fresnel for multiple-scattering bounces
    float3 F_avg = s.f0 + (1.0 - s.f0) / 21.0;
    float3 F_ms = (F_ss * F_avg) / max(1.0 - F_avg * E_ms, float3(1e-4));

    // Total specular energy (conserves 100% energy in White Furnace test!)
    float3 specEnergy = F_ss + F_ms * E_ms;
    float3 diffEnergy = (1.0 - s.metallic) * saturate(1.0 - specEnergy);

    float specOcc = ComputeSpecularOcclusion(NdotV, s.occlusion, s.roughness);
    float3 specularIBL = prefilteredSpec * specEnergy * specOcc;
    float3 diffuseIBL  = irradiance * s.albedo * diffEnergy * s.occlusion;

    return diffuseIBL + specularIBL;
}
