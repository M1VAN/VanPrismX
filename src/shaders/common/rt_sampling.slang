// VanPrismX - Ray Tracing Importance Sampling (Cosine Hemisphere, Spherical-Cap GGX VNDF, 3D O2m3 Z++)
// Academic Citations:
// - Tom Duff et al., "Building an Orthonormal Basis, Revisited", JCGT Vol. 6, No. 1 (2017), Listing 1.
// - Matt Pharr, Wenzel Jakob, and Greg Humphreys, "Physically Based Rendering" (4th Ed., 2023), §A.5.3.
// - Jonathan Dupuy and Anis Benyoub, "Sampling Visible GGX Normals with Spherical Caps",
//   Computer Graphics Forum (HPG 2023), Vol. 42, No. 8, Listing 1.
// - Eric Heitz, "Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs",
//   JCGT Vol. 3, No. 2 (2014), Section 5.2 (Height-Correlated Smith GGX G2/G1).
// - Abdalla G. M. Ahmed, Matt Pharr, and Hui Huang, "Z++: Temporal, Non-Uniform, and 3D Z Sampling",
//   ACM Trans. Graph. (SIGGRAPH Asia 2026), Vol. 45, No. 6, Article 210, Appendix A, Figure 15 (O2m3).
module rt_sampling;

import common.z_sampling;

public static const float k_RtPi    = 3.14159265358979323846;
public static const float k_RtTwoPi = 6.28318530717958647692;

// Cosine-weighted hemisphere sampling in local Z-up tangent space (Malley's Method).
public float3 SampleCosineHemisphere(float2 u) {
    float r = sqrt(saturate(u.x));
    float phi = k_RtTwoPi * u.y;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(saturate(1.0 - u.x));
    return float3(x, y, z);
}

// Dupuy & Benyoub (HPG 2023, Listing 1): Spherical-Cap GGX VNDF half-vector sampling in local Z-up space.
// Input Ve is view vector in local tangent space (Ve.z > 0), alpha = roughness^2.
public float3 SampleGGXVNDF_SphericalCap(float3 Ve, float alpha, float2 u) {
    float3 Vh = normalize(float3(alpha * Ve.x, alpha * Ve.y, max(Ve.z, 1e-4)));
    float phi = k_RtTwoPi * u.x;
    float z = fma(1.0 - u.y, 1.0 + Vh.z, -Vh.z);
    float sinTheta = sqrt(saturate(1.0 - z * z));
    float3 Hh = float3(sinTheta * cos(phi), sinTheta * sin(phi), z) + Vh;
    return normalize(float3(alpha * Hh.x, alpha * Hh.y, max(0.0, Hh.z)));
}

// Height-Correlated Smith GGX G2(V, L) / G1(V) throughput factor under GGX VNDF importance sampling
// (Eric Heitz, JCGT 2014, §5.2). Bounded in [0, 1].
public float EvalGgxVndfG2OverG1(float NdotV, float NdotL, float alpha) {
    float a2 = alpha * alpha;
    float nv = max(NdotV, 1e-4);
    float nl = max(NdotL, 1e-4);
    float lambdaV = 0.5 * (sqrt(1.0 + a2 * max(1.0 - nv * nv, 0.0) / (nv * nv)) - 1.0);
    float lambdaL = 0.5 * (sqrt(1.0 + a2 * max(1.0 - nl * nl, 0.0) / (nl * nl)) - 1.0);
    return (1.0 + lambdaV) / max(1.0 + lambdaV + lambdaL, 1e-6);
}

// Table-free 3D O2m3 low-discrepancy sequence (Ahmed, Pharr & Huang, SIGGRAPH Asia 2026, Appendix A, Fig. 15).
uint xO2m3(uint V) {
    V ^= ((V <<  2u) & 0xF3CF3CF3u) ^ ((V << 3u) & 0x41041041u);
    V ^= ((V <<  4u) & 0x3F03F03Fu);
    V ^= ((V <<  8u) & 0x0FFF000Fu);
    V ^= ((V << 16u) & 0x00FFFFFFu);
    return V;
}

uint yO2m3(uint V) {
    return xO2m3(((V >> 1u) & 0x45145145u) ^ (V & 0x85EB5EB5u) ^ ((V << 1u) & 0x8A28A28Au));
}

uint zO2m3(uint V) {
    return xO2m3(((V >> 1u) & 0x45145145u) ^ (V & 0x7AD7AD7Au) ^ ((V << 1u) & 0x8A28A28Au));
}

public float3 SampleO2m3(uint zIndex, uint3 seed) {
    const float k_InvPow32 = 2.3283064365386963e-10;
    uint V = reversebits(zIndex);
    // Reuse OwenScramble from common.z_sampling (reverses MSB-first -> LSB-first before Laine-Karras hash, then flips back).
    return float3(
        OwenScramble(xO2m3(V), seed.x),
        OwenScramble(yO2m3(V), seed.y),
        OwenScramble(zO2m3(V), seed.z)
    ) * k_InvPow32;
}
