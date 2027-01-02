// VanPrismX - Emissive & HDRI Many-Light ReSTIR DI Common Math & Helpers
// Academic Citations:
// - Bitterli et al., "Spatiotemporal Reservoir Resampling for Real-Time Ray Tracing with Dynamic Direct Lighting"
//   (ReSTIR DI), ACM Trans. Graph. (SIGGRAPH 2020), Vol. 39, No. 4, Algorithm 3.
// - Lin et al., "Generalized Resampled Importance Sampling: Foundations of ReSTIR" (GRIS),
//   ACM Trans. Graph. (SIGGRAPH 2022), Vol. 41, No. 4, Equations 2, 19, 38 & Sections 6.2, 6.4.
// - Kettunen et al., "Reciprocal Reuse, Vector Weights, and Adaptive Duplication Capping for ReSTIR"
//   (NVIDIA Research, 2026), Sections 3, 5, 6.3.
// - Compatibility-Guided Neighbor Selection for ReSTIR (NVIDIA Research, 2026), Equations 14-15.
// - Efraimidis & Spirakis, "Weighted Random Sampling with a Reservoir", Information Processing Letters (2006).
// - Shirley & Chiu, "A Low Distortion Map Between Disk and Square", Journal of Graphics Tools (1997).
// - Roberts, "The Unreasonable Effectiveness of Quasirandom Sequences" (2018), R2 Plastic Constant.
module restir_di;

import common.gpu_types;
import common.bindless;
import common.barycentrics;
import common.pbr;

public static const uint k_RestirTileCount = 128u;
public static const uint k_RestirTileSize  = 1024u;

public uint PcgHash(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

public float Rand01(inout uint state) {
    return float(PcgHash(state) >> 8u) * (1.0 / 16777216.0);
}

public float Rec709Luminance(float3 rgb) {
    return max(0.0, dot(rgb, float3(0.2126, 0.7152, 0.0722)));
}

// Compact octahedral unit-normal encoding into 32-bit uint (2x16-bit unorm).
public uint OctEncodeNormal(float3 n) {
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    float2 p = n.xy / max(l1, 1e-7);
    if (n.z < 0.0) {
        float2 s = float2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
        p = (1.0 - abs(p.yx)) * s;
    }
    uint2 q = uint2(round(saturate(p * 0.5 + 0.5) * 65535.0));
    return (q.x & 0xFFFFu) | ((q.y & 0xFFFFu) << 16u);
}

public float3 OctDecodeNormal(uint packed) {
    float2 p = float2(float(packed & 0xFFFFu), float((packed >> 16u) & 0xFFFFu)) * (2.0 / 65535.0) - 1.0;
    float3 n = float3(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        float2 s = float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
        n.xy = (1.0 - abs(n.yx)) * s;
    }
    return normalize(n);
}

public GpuDiReservoir CreateEmptyReservoir() {
    GpuDiReservoir r;
    r.targetPosOrDir  = float3(0.0);
    r.lightIndex      = k_RestirLightNone;
    r.radiance        = float3(0.0);
    r.weightSum       = 0.0;
    r.rgbVectorWeight = float3(0.0);
    r.W               = 0.0;
    r.M               = 0u;
    r.randomSeed      = 0u;
    r.octLightNormal  = 0u;
    r.targetPdf       = 0.0;
    return r;
}

public struct RestirSurface {
    public float3 worldPos;
    public float3 faceNormal;
    public float3 V;
    public float2 dfg;
    public PbrSurface pbr;
    public bool valid;
};

public RestirSurface DecodeRestirSurface(
    GpuFrameUniforms* frame,
    Texture2D<uint2> visTex,
    uint2 pixelCoord,
    uint2 screenExtent
) {
    RestirSurface outSurf;
    outSurf.valid = false;
    outSurf.worldPos = float3(0.0);
    outSurf.faceNormal = float3(0.0, 1.0, 0.0);
    outSurf.V = float3(0.0, 0.0, 1.0);
    outSurf.dfg = float2(1.0, 0.0);
    outSurf.pbr.albedo = float3(0.0);
    outSurf.pbr.normal = float3(0.0, 1.0, 0.0);
    outSurf.pbr.geometricNormal = float3(0.0, 1.0, 0.0);
    outSurf.pbr.emissive = float3(0.0);
    outSurf.pbr.metallic = 0.0;
    outSurf.pbr.roughness = 0.5;
    outSurf.pbr.occlusion = 1.0;
    outSurf.pbr.f0 = float3(0.04);

    if (pixelCoord.x >= screenExtent.x || pixelCoord.y >= screenExtent.y) {
        return outSurf;
    }

    uint2 vis = visTex.Load(int3(pixelCoord, 0));
    if (vis.x == 0xFFFFFFFFu || vis.y == 0xFFFFFFFFu) {
        return outSurf;
    }

    uint meshletID   = vis.x & 0x7FFFFFFFu;
    uint primitiveID = vis.y;

    Meshlet* meshlets = (Meshlet*)frame->meshletsAddr;
    Meshlet meshlet = meshlets[meshletID];

    uint8_t* meshletTriangles = (uint8_t*)frame->meshletTrianglesAddr;
    uint triOffset = meshlet.triangleOffset + primitiveID * 3u;
    uint i0 = uint(meshletTriangles[triOffset + 0u]);
    uint i1 = uint(meshletTriangles[triOffset + 1u]);
    uint i2 = uint(meshletTriangles[triOffset + 2u]);

    uint* meshletVertices = (uint*)frame->meshletVerticesAddr;
    uint gIdx0 = meshletVertices[meshlet.vertexOffset + i0];
    uint gIdx1 = meshletVertices[meshlet.vertexOffset + i1];
    uint gIdx2 = meshletVertices[meshlet.vertexOffset + i2];

    VertexPosition* positions = (VertexPosition*)frame->vertexPositionsAddr;
    VertexAttribute* attrs    = (VertexAttribute*)frame->vertexAttributesAddr;

    float3 pos0 = positions[gIdx0].position;
    float3 pos1 = positions[gIdx1].position;
    float3 pos2 = positions[gIdx2].position;
    VertexAttribute a0 = attrs[gIdx0];
    VertexAttribute a1 = attrs[gIdx1];
    VertexAttribute a2 = attrs[gIdx2];

    float4 p0 = mul(frame->viewProj, float4(pos0, 1.0));
    float4 p1 = mul(frame->viewProj, float4(pos1, 1.0));
    float4 p2 = mul(frame->viewProj, float4(pos2, 1.0));
    BarycentricDeriv bary = ComputeAnalyticalBarycentrics(
        p0, p1, p2, float2(pixelCoord) + 0.5, float2(screenExtent)
    );

    float3 worldPos = Interpolate3(pos0, pos1, pos2, bary.lambda);
    float3 V = normalize(frame->cameraPosAndExposure.xyz - worldPos);
    float3 rawCross = cross(pos1 - pos0, pos2 - pos0);
    float3 n0 = OctDecode(a0.octNormal, false);
    float3 n1 = OctDecode(a1.octNormal, false);
    float3 n2 = OctDecode(a2.octNormal, false);
    float3 interpN = normalize(Interpolate3(n0, n1, n2, bary.lambda));
    float3 dNdx = Interpolate3(n0, n1, n2, bary.ddx);
    float3 dNdy = Interpolate3(n0, n1, n2, bary.ddy);
    float3 faceN = (dot(rawCross, rawCross) > 1e-12) ? normalize(rawCross) : interpN;
    if (dot(faceN, interpN) < 0.0) {
        faceN = -faceN;
    }

    GpuMaterial* materials = (GpuMaterial*)frame->materialsAddr;
    GpuMaterial mat = materials[meshlet.GetMaterialIndex()];
    if ((mat.flags & k_MaterialFlagDoubleSided) != 0u && dot(interpN, V) < 0.0) {
        interpN = -interpN;
        faceN   = -faceN;
    }

    float2 uv = Interpolate2(a0.uv, a1.uv, a2.uv, bary.lambda);
    uv = TransformUV(uv, mat.uvOffset, mat.uvScale, mat.uvRotation);

    float4 baseSample = SampleBindless2DLevel(mat.baseColorTexIdx, mat.samplerIdx, uv, 0.0);
    float4 ormSample  = SampleBindless2DLevel(mat.ormTexIdx,       mat.samplerIdx, uv, 0.0);

    float3 albedo = baseSample.rgb * mat.baseColorFactor.rgb;
    float metallic = saturate(ormSample.b * mat.metallicFactor);
    float baseRoughness = max(saturate(ormSample.g * mat.roughnessFactor), 0.045);
    float roughness = max(ApplyGeometricSpecularAA(baseRoughness, dNdx, dNdy), 0.045);

    float3 dielectricF0 = float3(pow((mat.ior - 1.0) / (mat.ior + 1.0), 2.0));
    float3 f0 = lerp(dielectricF0, albedo, metallic);

    float NdotV = max(dot(interpN, V), 1e-4);
    float2 dfg = g_textures[frame->dfgLutTexIdx]
        .SampleLevel(g_samplers[k_SamplerLinearClampNoMips], float2(NdotV, roughness), 0.0).rg;

    outSurf.worldPos = worldPos;
    outSurf.faceNormal = faceN;
    outSurf.V = V;
    outSurf.dfg = dfg;
    outSurf.pbr.albedo = albedo;
    outSurf.pbr.normal = interpN;
    outSurf.pbr.geometricNormal = faceN;
    outSurf.pbr.emissive = float3(0.0);
    outSurf.pbr.metallic = metallic;
    outSurf.pbr.roughness = roughness;
    outSurf.pbr.occlusion = 1.0;
    outSurf.pbr.f0 = f0;
    outSurf.valid = true;
    return outSurf;
}

// Lightweight geometry-only VisibilityBuffer decode (worldPos + shading normal; zero texture/material/DFG fetches).
// Used by Stage 2B Compatibility-Guided Neighbor Selection to avoid 12x full material decodes per pixel.
public bool DecodeRestirPosNormal(
    GpuFrameUniforms* frame,
    Texture2D<uint2> visTex,
    uint2 pixelCoord,
    uint2 screenExtent,
    out float3 outWorldPos,
    out float3 outNormal
) {
    outWorldPos = float3(0.0);
    outNormal   = float3(0.0, 1.0, 0.0);
    if (pixelCoord.x >= screenExtent.x || pixelCoord.y >= screenExtent.y) {
        return false;
    }

    uint2 vis = visTex.Load(int3(pixelCoord, 0));
    if (vis.x == 0xFFFFFFFFu || vis.y == 0xFFFFFFFFu) {
        return false;
    }

    uint meshletID   = vis.x & 0x7FFFFFFFu;
    uint primitiveID = vis.y;

    Meshlet* meshlets = (Meshlet*)frame->meshletsAddr;
    Meshlet meshlet = meshlets[meshletID];

    uint8_t* meshletTriangles = (uint8_t*)frame->meshletTrianglesAddr;
    uint triOffset = meshlet.triangleOffset + primitiveID * 3u;
    uint i0 = uint(meshletTriangles[triOffset + 0u]);
    uint i1 = uint(meshletTriangles[triOffset + 1u]);
    uint i2 = uint(meshletTriangles[triOffset + 2u]);

    uint* meshletVertices = (uint*)frame->meshletVerticesAddr;
    uint gIdx0 = meshletVertices[meshlet.vertexOffset + i0];
    uint gIdx1 = meshletVertices[meshlet.vertexOffset + i1];
    uint gIdx2 = meshletVertices[meshlet.vertexOffset + i2];

    VertexPosition* positions = (VertexPosition*)frame->vertexPositionsAddr;
    VertexAttribute* attrs    = (VertexAttribute*)frame->vertexAttributesAddr;

    float3 pos0 = positions[gIdx0].position;
    float3 pos1 = positions[gIdx1].position;
    float3 pos2 = positions[gIdx2].position;

    float4 p0 = mul(frame->viewProj, float4(pos0, 1.0));
    float4 p1 = mul(frame->viewProj, float4(pos1, 1.0));
    float4 p2 = mul(frame->viewProj, float4(pos2, 1.0));
    BarycentricDeriv bary = ComputeAnalyticalBarycentrics(
        p0, p1, p2, float2(pixelCoord) + 0.5, float2(screenExtent)
    );

    outWorldPos = Interpolate3(pos0, pos1, pos2, bary.lambda);
    float3 n0 = OctDecode(attrs[gIdx0].octNormal, false);
    float3 n1 = OctDecode(attrs[gIdx1].octNormal, false);
    float3 n2 = OctDecode(attrs[gIdx2].octNormal, false);
    outNormal = normalize(Interpolate3(n0, n1, n2, bary.lambda));
    return true;
}

// Evaluates unshadowed direct light contribution F (linear RGB) for either an emissive triangle or HDRI sample.
// Outputs unit ray direction outL and shadow ray distance outTMax.
public float3 EvaluateRestirLightContribution(
    RestirSurface surf,
    float3 targetPosOrDir,
    uint lightIndex,
    uint octLightNormal,
    float3 radiance,
    out float3 outL,
    out float outTMax
) {
    if (lightIndex == k_RestirLightNone) {
        outL = float3(0.0, 1.0, 0.0);
        outTMax = 0.0;
        return float3(0.0);
    }

    if (lightIndex == k_RestirLightHdri) {
        outL = normalize(targetPosOrDir);
        outTMax = 1e5;
        if (dot(surf.faceNormal, outL) <= 0.0) {
            return float3(0.0);
        }
        return EvaluateDirectPBR(surf.pbr, surf.V, outL, radiance, surf.dfg);
    }

    float3 toLight = targetPosOrDir - surf.worldPos;
    float dist2 = dot(toLight, toLight);
    if (dist2 < 1e-6) {
        outL = float3(0.0, 1.0, 0.0);
        outTMax = 0.0;
        return float3(0.0);
    }
    float dist = sqrt(dist2);
    outL = toLight / dist;
    outTMax = max(dist - 1e-3, 0.0);

    if (dot(surf.faceNormal, outL) <= 0.0) {
        return float3(0.0);
    }
    float3 lightN = OctDecodeNormal(octLightNormal);
    float cosLight = max(dot(lightN, -outL), 0.0);
    if (cosLight <= 0.0) {
        return float3(0.0);
    }
    float geom = cosLight / max(dist2, 1e-4);
    return EvaluateDirectPBR(surf.pbr, surf.V, outL, radiance * geom, surf.dfg);
}

// Compatibility-Guided Neighbor Selection metric (NVIDIA Research 2026, Equations 14-15):
// h(x1, y1) = exp(-||x1 - y1|| / s) * max(dot(n_x, n_y), 0)^8, where s = sqrt(0.05 * d^2 / pi).
public float ComputeNeighborCompatibility(
    float3 posA,
    float3 normA,
    float3 posB,
    float3 normB,
    float camDist
) {
    float s = max(sqrt(0.05 * camDist * camDist / k_Pi), 1e-3);
    float posTerm = exp(-length(posA - posB) / s);
    float nd = saturate(dot(normA, normB));
    float nd2 = nd * nd;
    float nd4 = nd2 * nd2;
    float normTerm = nd4 * nd4; // nd^8
    return posTerm * normTerm;
}

// Adaptive Temporal Duplication Cap (Kettunen et al., NVIDIA Research 2026, Section 5):
// c_Cap = lerp(c_CapDefault, 1.0, D^0.1).
public float ComputeAdaptiveTemporalCap(float duplicationD, float defaultCap) {
    return lerp(defaultCap, 1.0, pow(saturate(duplicationD), 0.1));
}

// Confidence-Weighted O(M) Defensive Pairwise MIS (Lin et al., SIGGRAPH 2022 GRIS, Eq. 38 & Section 6.2).
// Guarantees exact partition of unity: m_c + sum_j(m_j) == 1.0.
public void EvalDefensivePairwiseMis(
    float mCurr,
    float mNeighbor,
    float mNeighborSum,
    float pHatCurrAtNeighbor,
    float pHatNeighborAtNeighbor,
    float pHatCurrAtCurr,
    float pHatNeighborAtCurr,
    out float outNeighborWeight,
    out float outCanonicalContrib
) {
    float mTotal = max(mCurr + mNeighborSum, 1.0);
    float denomN = mCurr * pHatCurrAtNeighbor + mNeighborSum * pHatNeighborAtNeighbor;
    float qN = (denomN > 0.0) ? ((mCurr * pHatCurrAtNeighbor) / denomN) : 1.0;
    outNeighborWeight = (mNeighbor / mTotal) * (1.0 - qN);

    float denomC = mCurr * pHatCurrAtCurr + mNeighborSum * pHatNeighborAtCurr;
    float qC = (denomC > 0.0) ? ((mCurr * pHatCurrAtCurr) / denomC) : 1.0;
    outCanonicalContrib = (mNeighbor / mTotal) * qC;
}

// Shirley & Chiu (1997) concentric square-to-disk mapping for [0, 1]^2 -> unit disk.
public float2 ConcentricSampleDisk(float2 u) {
    float2 uOffset = 2.0 * u - 1.0;
    if (uOffset.x == 0.0 && uOffset.y == 0.0) {
        return float2(0.0);
    }
    float theta;
    float r;
    if (abs(uOffset.x) > abs(uOffset.y)) {
        r = uOffset.x;
        theta = (k_Pi * 0.25) * (uOffset.y / uOffset.x);
    } else {
        r = uOffset.y;
        theta = (k_Pi * 0.5) - (k_Pi * 0.25) * (uOffset.x / uOffset.y);
    }
    return r * float2(cos(theta), sin(theta));
}

// Roberts (2018) R2 low-discrepancy 2D quasirandom sequence (plastic constant).
public float2 SampleR2(uint index, float2 seedOffset) {
    const float2 k_Alpha = float2(0.7548776662, 0.5698402910);
    return frac(seedOffset + float(index) * k_Alpha);
}
