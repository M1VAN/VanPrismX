// VanPrismX - Non-Uniform Z++ HDRI Importance Sampling & Veach Power-Heuristic MIS
module hdri_sampling;

import common.z_sampling;

public static const uint k_HdriSatDepth     = 12u;
public static const uint k_HdriSatLeafCount = 4096u; // 2^12 equal-mass leaf rectangles (64 KiB)

// Matches vpx::assets::HdriSplitNode (8 bytes).
public struct HdriSplitNode {
    public float splitCoord;
    public uint axis; // 0 = X (u), 1 = Y (v)
};

// Converts equirectangular UV in [0, 1]^2 to unit world direction (phi = 2*pi*(u - 0.5), theta = pi*v).
public float3 EquirectUvToDir(float2 uv) {
    const float k_Pi    = 3.14159265359;
    const float k_TwoPi = 6.28318530718;
    float phi = (uv.x - 0.5) * k_TwoPi;
    float theta = uv.y * k_Pi;
    float sinTheta = sin(theta);
    return float3(sinTheta * cos(phi), cos(theta), sinTheta * sin(phi));
}

public float2 DirToEquirectUv(float3 dir) {
    const float k_InvTwoPi = 0.15915494309;
    const float k_InvPi    = 0.31830988618;
    // Guard against SPIR-V Atan2(0, 0) undefined behavior at exact +/-Y poles.
    float phi = (abs(dir.x) + abs(dir.z) > 1e-7) ? atan2(dir.z, dir.x) : 0.0;
    return float2(
        phi * k_InvTwoPi + 0.5,
        acos(clamp(dir.y, -1.0, 1.0)) * k_InvPi
    );
}

// O(1) branch-free HDRI importance sampling (1 BDA load, 0 binary search).
// Ref: Abdalla G. M. Ahmed, Matt Pharr, and Hui Huang,
// "Z++: Temporal, Non-Uniform, and 3D Z Sampling",
// ACM Trans. Graph. (SIGGRAPH Asia 2026), Vol. 45, No. 6, Article 210, Section 4.2, Algorithm 2.
// Input V is a bit-reversed 32-bit Z-sample index (e.g., reversebits(ComputeTemporalZIndex(...))).
public void SampleHdriNonUniformZpp(
    uint V,
    float4* satRects,
    out float3 outDir,
    out float outPdfOmega
) {
    const float k_InvPow32 = 2.3283064365386963e-10;
    const float k_Pi       = 3.14159265359;
    const float k_TwoPiSq  = 19.739208802178716; // 2 * pi^2

    uint leafIdx = V >> (32u - k_HdriSatDepth);
    float4 r = satRects[leafIdx]; // (x0, y0, x1, y1) in [0, 1]^2
    uint vPrime = V << k_HdriSatDepth;
    // vPrime is bit-reversed: x is direct, while Dim-1 Sobol P(vPrime) reverses vPrime back for standard direction numbers.
    float2 sub = float2(float(vPrime), float(SobolDim1(reversebits(vPrime)))) * k_InvPow32;

    float2 uv = float2(r.x + sub.x * (r.z - r.x), r.y + sub.y * (r.w - r.y));
    float area = max((r.z - r.x) * (r.w - r.y), 1e-12);
    float pdfUv = 1.0 / (float(k_HdriSatLeafCount) * area);

    outDir = EquirectUvToDir(uv);
    outPdfOmega = pdfUv / max(k_TwoPiSq * sin(k_Pi * uv.y), 1e-6);
}

// O(D) split-tree PDF lookup (12 comparisons, 0 texture reads) for MIS evaluation on BSDF miss rays.
// Ref: Abdalla G. M. Ahmed, Matt Pharr, and Hui Huang (SIGGRAPH Asia 2026), Section 4.2.
public float EvaluateHdriPdf(float3 dir, HdriSplitNode* splitTree, float4* satRects) {
    const float k_Pi      = 3.14159265359;
    const float k_TwoPiSq = 19.739208802178716;

    float2 uv = DirToEquirectUv(dir);
    uint k = 1u;
    [unroll]
    for (uint d = 0u; d < k_HdriSatDepth; ++d) {
        HdriSplitNode node = splitTree[k];
        float coord = (node.axis == 0u) ? uv.x : uv.y;
        k = (coord < node.splitCoord) ? (k * 2u) : (k * 2u + 1u);
    }

    float4 r = satRects[k - k_HdriSatLeafCount];
    float area = max((r.z - r.x) * (r.w - r.y), 1e-12);
    float pdfUv = 1.0 / (float(k_HdriSatLeafCount) * area);
    return pdfUv / max(k_TwoPiSq * sin(k_Pi * uv.y), 1e-6);
}

// Multiple Importance Sampling Power Heuristic (beta = 2), scale-normalized to avoid float32 overflow/underflow.
// Ref: Eric Veach and Leonidas J. Guibas, "Optimally Combining Sampling Techniques for Monte Carlo Rendering",
// Proceedings of SIGGRAPH 1995, Section 9.2.
public float PowerHeuristicMis(float pA, float pB) {
    float m = max(pA, pB);
    if (m <= 0.0) {
        return 0.0;
    }
    float a = pA / m;
    float b = pB / m;
    return (a * a) / (a * a + b * b);
}
