// VanPrismX - Mask-Free Temporal Z++ Sampling, Owen-Scrambled Sobol2D, Concentric Disk & Duff ONB
module z_sampling;

// Ref: Guy M. Morton, "A Computer Oriented Geodetic Data Base and a New Technique in File Sequencing"
// (IBM Technical Report, 1966) — 2D bit-interleaving ("magic bits") for Morton Z-order curve indexing.
public uint Part1By1(uint x) {
    x &= 0x0000FFFFu;
    x = (x | (x << 8u)) & 0x00FF00FFu;
    x = (x | (x << 4u)) & 0x0F0F0F0Fu;
    x = (x | (x << 2u)) & 0x33333333u;
    x = (x | (x << 1u)) & 0x55555555u;
    return x;
}

// Ref: Abdalla G. M. Ahmed, Matt Pharr, and Hui Huang,
// "Z++: Temporal, Non-Uniform, and 3D Z Sampling",
// ACM Trans. Graph. (SIGGRAPH Asia 2026), Vol. 45, No. 6, Article 210, Section 4.1, Eqs. (3), (5), (6).
public uint ComputeTemporalZIndex(uint2 pixelCoord, uint frameIndex) {
    uint morton = Part1By1(pixelCoord.x) | (Part1By1(pixelCoord.y) << 1u);
    uint interlacedFrame = frameIndex ^ ((frameIndex & 0xAAAAAAAAu) << 1u); // Eq. (5): hierarchical temporal interlacing (TZ)
    uint stz = morton ^ (morton << 2u);                                     // Eq. (6): spatiotemporal interlacing (STZ)
    return stz ^ interlacedFrame;                                           // Eq. (3): per-frame XOR complement
}

// Ref: Samuli Laine and Tero Karras, "Stratified Sampling for Stochastic Transparency"
// (Computer Graphics Forum / EGSR 2011, Vol. 30, No. 4);
// Brent Burley, "Practical Hash-based Owen Scrambling"
// (Journal of Computer Graphics Techniques / JCGT 2020, Vol. 9, No. 4, pp. 1-20).
// Operates on an MSB-first 32-bit coordinate: reverses bits so carries propagate coarse->fine, mixes, reverses back.
public uint OwenScramble(uint x, uint seed) {
    x = reversebits(x);
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return reversebits(x);
}

// Ref: Ilya M. Sobol', "On the distribution of points in a cube and the approximate evaluation of integrals"
// (USSR Computational Mathematics and Mathematical Physics, Vol. 7, No. 4, 1967).
// Dimension 1 generator using primitive polynomial (x + 1), generating Pascal-triangle direction numbers via v_i ^= v_{i-1} >> 1.
public uint SobolDim1(uint index) {
    uint result = 0u;
    uint v = 1u << 31u;
    while (index != 0u) {
        if ((index & 1u) != 0u) {
            result ^= v;
        }
        index >>= 1u;
        v ^= v >> 1u;
    }
    return result;
}

// Ref: Ilya M. Sobol' (1967) 2D low-discrepancy sequence (Dim 0 = base-2 radical inverse, Dim 1 = SobolDim1),
// randomized via Burley (2020) hash-based Owen scrambling.
public float2 Sobol2D(uint index, uint seed) {
    const float k_InvPow32 = 2.3283064365386963e-10;
    uint x = OwenScramble(reversebits(index), seed);
    uint y = OwenScramble(SobolDim1(index), seed ^ 0x9E3779B9u);
    return float2(float(x), float(y)) * k_InvPow32;
}

// Ref: Peter Shirley and Kenneth Chiu, "A Low Distortion Map Between Disk and Square"
// (Journal of Graphics Tools, Vol. 2, No. 3, pp. 45-52, 1997).
public float2 ConcentricSampleDisk(float2 u) {
    float2 offset = 2.0 * u - 1.0;
    if (offset.x == 0.0 && offset.y == 0.0) {
        return float2(0.0, 0.0);
    }
    float theta;
    float r;
    if (abs(offset.x) > abs(offset.y)) {
        r = offset.x;
        theta = 0.78539816339 * (offset.y / offset.x);
    } else {
        r = offset.y;
        theta = 1.57079632679 - 0.78539816339 * (offset.x / offset.y);
    }
    return r * float2(cos(theta), sin(theta));
}

// Ref: Tom Duff, James Burgess, Per Christensen, Christophe Hery, Andrew Kensler, Max Liani,
// and Ryusuke Villemin, "Building an Orthonormal Basis, Revisited"
// (Journal of Computer Graphics Techniques / JCGT 2017, Vol. 6, No. 1, pp. 1-8, Listing 3).
public void BuildOrthonormalBasis(float3 n, out float3 t, out float3 b) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float bxy = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * bxy, -s * n.x);
    b = float3(bxy, s + n.y * n.y * a, -n.y);
}
