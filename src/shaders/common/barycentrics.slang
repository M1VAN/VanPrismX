module barycentrics;

public struct BarycentricDeriv {
    public float3 lambda;
    public float3 ddx;
    public float3 ddy;
};

public float DifferenceOfProducts(float a, float b, float c, float d) {
    float cd = c * d;
    float err = fma(-c, d, cd);
    float dop = fma(a, b, -cd);
    return dop + err;
}

// Analytical perspective-correct barycentrics + screen-space partial derivatives (Schultz / Filmic Worlds quotient rule)
public BarycentricDeriv ComputeAnalyticalBarycentrics(
    float4 p0,
    float4 p1,
    float4 p2,
    float2 pixelCenter,
    float2 screenExtent
) {
    BarycentricDeriv res;
    res.lambda = float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    res.ddx = float3(0.0, 0.0, 0.0);
    res.ddy = float3(0.0, 0.0, 0.0);

    // Near-plane guard: avoid dividing by zero/negative w
    if (p0.w <= 1e-4 || p1.w <= 1e-4 || p2.w <= 1e-4) {
        return res;
    }

    float3 invW = float3(1.0 / p0.w, 1.0 / p1.w, 1.0 / p2.w);
    float2 s0 = ((p0.xy * invW.x) * 0.5 + 0.5) * screenExtent;
    float2 s1 = ((p1.xy * invW.y) * 0.5 + 0.5) * screenExtent;
    float2 s2 = ((p2.xy * invW.z) * 0.5 + 0.5) * screenExtent;

    float area = DifferenceOfProducts(s1.x - s0.x, s2.y - s0.y, s2.x - s0.x, s1.y - s0.y);
    if (abs(area) < 1e-6) {
        return res;
    }

    float invArea = 1.0 / area;

    // Screen-space linear edge functions divided by signed area
    float3 dwdx = float3(s1.y - s2.y, s2.y - s0.y, s0.y - s1.y) * invArea;
    float3 dwdy = float3(s2.x - s1.x, s0.x - s2.x, s1.x - s0.x) * invArea;

    float w0 = DifferenceOfProducts(s1.x - pixelCenter.x, s2.y - pixelCenter.y, s2.x - pixelCenter.x, s1.y - pixelCenter.y) * invArea;
    float w1 = DifferenceOfProducts(s2.x - pixelCenter.x, s0.y - pixelCenter.y, s0.x - pixelCenter.x, s2.y - pixelCenter.y) * invArea;
    float w2 = 1.0 - w0 - w1;
    float3 w = float3(w0, w1, w2);

    // Perspective-correct weights: lambda_i = (w_i * invW_i) / sum_j(w_j * invW_j)
    float3 num = w * invW;
    float denom = dot(w, invW);
    if (abs(denom) < 1e-12) {
        return res;
    }
    float invDenom = 1.0 / denom;
    res.lambda = num * invDenom;

    // Quotient rule: d(num/denom)/dx = (dnum/dx - lambda * ddenom/dx) / denom
    float3 dnumdx = dwdx * invW;
    float3 dnumdy = dwdy * invW;
    float ddenomdx = dot(dwdx, invW);
    float ddenomdy = dot(dwdy, invW);

    res.ddx = (dnumdx - res.lambda * ddenomdx) * invDenom;
    res.ddy = (dnumdy - res.lambda * ddenomdy) * invDenom;

    // Clamp only extreme sliver derivatives to prevent NaN/Inf in SampleGrad
    if (any(isnan(res.ddx)) || any(isinf(res.ddx)) || any(isnan(res.ddy)) || any(isinf(res.ddy))) {
        res.ddx = float3(0.0);
        res.ddy = float3(0.0);
    }
    return res;
}

public float2 Interpolate2(float2 a, float2 b, float2 c, float3 w) {
    return a * w.x + b * w.y + c * w.z;
}

public float3 Interpolate3(float3 a, float3 b, float3 c, float3 w) {
    return a * w.x + b * w.y + c * w.z;
}

// KHR_texture_transform: glTF spec UV' = R(rot) * S(scale) * UV + offset
public float2 TransformUV(float2 uv, float2 offset, float2 scale, float rotation) {
    float c = cos(rotation);
    float s = sin(rotation);
    float2 scaledUv = uv * scale;
    return float2(c * scaledUv.x + s * scaledUv.y, -s * scaledUv.x + c * scaledUv.y) + offset;
}

// Jacobian of UV' w.r.t. screen x/y is R(rot) * S(scale) * dUV
public void ApplyTextureTransform(
    inout float2 uv,
    inout float2 ddx,
    inout float2 ddy,
    float2 offset,
    float2 scale,
    float rotation
) {
    float c = cos(rotation);
    float s = sin(rotation);

    float2 scaledUv = uv * scale;
    uv = float2(c * scaledUv.x + s * scaledUv.y, -s * scaledUv.x + c * scaledUv.y) + offset;

    float2 scaledDdx = ddx * scale;
    ddx = float2(c * scaledDdx.x + s * scaledDdx.y, -s * scaledDdx.x + c * scaledDdx.y);

    float2 scaledDdy = ddy * scale;
    ddy = float2(c * scaledDdy.x + s * scaledDdy.y, -s * scaledDdy.x + c * scaledDdy.y);
}

public float3 OctDecode(uint packed, bool maskSignLsb) {
    int ix = int(packed << 16u) >> 16;
    int iy = int(packed) >> 16;
    if (maskSignLsb) {
        iy = iy & ~1;
    }
    float invScale = maskSignLsb ? (1.0 / 32766.0) : (1.0 / 32767.0);
    float2 e = float2(float(ix) * (1.0 / 32767.0), float(iy) * invScale);
    float3 v = float3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        float2 s = float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * s;
    }
    return normalize(v);
}

public float DecodeTangentSign(uint packedTangentAndSign) {
    return (((packedTangentAndSign >> 16u) & 1u) != 0u) ? -1.0 : 1.0;
}

public float3x3 BuildTBN(float3 N, float3 T, float sign) {
    float3 tOrtho = T - N * dot(N, T);
    float tLenSq = dot(tOrtho, tOrtho);
    float3 Tnorm = (tLenSq > 1e-6) ? (tOrtho * rsqrt(tLenSq)) : normalize(cross(abs(N.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0), N));
    float3 B = cross(N, Tnorm) * sign;
    return float3x3(Tnorm, B, N);
}
