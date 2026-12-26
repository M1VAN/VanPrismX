// VanPrismX - Modular Tile-Based Visibility Buffer PBR Resolve (16x16 tiles, Analytical SampleGrad + Split-Sum IBL)
import common.gpu_types;
import common.bindless;
import common.barycentrics;
import common.pbr;
import common.ibl;

struct ResolvePushConstants {
    uint64_t frameUniformsAddr;
    uint2 screenExtent;
    uint hizTexIdx;
    int hizMipPreview;
    uint2 hizExtent;
};

[[vk::push_constant]]
ResolvePushConstants pushConstants;

// Set 0 is BindlessHeap (g_textures[], g_samplers[16], g_cubemaps[])
// Set 1 is Push Descriptors for per-pass targets
[[vk::binding(0, 1)]]
Texture2D<uint2> visibilityTexture;

[[vk::binding(1, 1)]]
RWTexture2D<float4> outputHdrTexture;

float3 GetMeshletDebugColor(uint id) {
    uint hash = id * 747796405u + 2891336453u;
    hash = ((hash >> ((hash >> 28u) + 4u)) ^ hash) * 277803737u;
    hash = (hash >> 22u) ^ hash;
    return float3(
        float((hash >> 0) & 0xFF) / 255.0,
        float((hash >> 8) & 0xFF) / 255.0,
        float((hash >> 16) & 0xFF) / 255.0
    );
}

float3 GetMipHeatmapColor(float lod) {
    float t = saturate(lod / 6.0);
    float3 c0 = float3(0.05, 0.25, 0.95); // Mip 0: Blue
    float3 c1 = float3(0.05, 0.85, 0.35); // Mip 2: Green
    float3 c2 = float3(0.95, 0.85, 0.10); // Mip 4: Yellow
    float3 c3 = float3(0.95, 0.15, 0.05); // Mip 6+: Red
    if (t < 0.333) return lerp(c0, c1, t * 3.0);
    if (t < 0.666) return lerp(c1, c2, (t - 0.333) * 3.0);
    return lerp(c2, c3, (t - 0.666) * 3.0);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 pixelCoord = dispatchThreadID.xy;
    if (pixelCoord.x >= pushConstants.screenExtent.x || pixelCoord.y >= pushConstants.screenExtent.y) {
        return;
    }

    GpuFrameUniforms* frame = (GpuFrameUniforms*)pushConstants.frameUniformsAddr;

    // 0. Hi-Z Pyramid Mip Preview (debugMode == 9, covers both geometry & sky texels)
    if (frame->debugMode == 9u && pushConstants.hizMipPreview >= 0 && pushConstants.hizTexIdx != 0u &&
        pushConstants.hizExtent.x > 0u && pushConstants.hizExtent.y > 0u) {
        uint mip = min(uint(pushConstants.hizMipPreview), 31u);
        uint2 mipDim = max(pushConstants.hizExtent >> mip, uint2(1u, 1u));
        float2 uv = (float2(pixelCoord) + float2(0.5, 0.5)) / float2(pushConstants.screenExtent);
        int2 tc = clamp(int2(floor(uv * float2(mipDim))), int2(0, 0), int2(mipDim) - int2(1, 1));
        float d = g_textures[pushConstants.hizTexIdx].Load(int3(tc, int(mip))).r;
        float visVal = sqrt(sqrt(saturate(d * 100.0)));
        outputHdrTexture[pixelCoord] = float4(visVal, visVal, visVal, 1.0);
        return;
    }

    uint2 vis = visibilityTexture[pixelCoord];
    uint rawMeshletID = vis.x;
    uint primitiveID = vis.y;

    float2 extent = float2(pushConstants.screenExtent);
    float2 pixelCenter = float2(pixelCoord) + float2(0.5, 0.5);

    // 1. Sky Background (Pure Linear HDR) — check sentinel BEFORE unmasking bit 31 phase tag
    if (rawMeshletID == 0xFFFFFFFFu || primitiveID == 0xFFFFFFFFu) {
        if (frame->debugMode == 8u) {
            outputHdrTexture[pixelCoord] = float4(1.0, 1.0, 1.0, 1.0); // White Furnace background
            return;
        }
        float2 ndc = (pixelCenter / extent) * 2.0 - 1.0;
        float4 worldNear = mul(frame->invViewProj, float4(ndc, 1.0, 1.0));
        float4 worldMid  = mul(frame->invViewProj, float4(ndc, 0.5, 1.0));
        float3 rayDir = normalize((worldMid.xyz / worldMid.w) - (worldNear.xyz / worldNear.w));
        float3 sky = EvaluateProceduralSky(rayDir, normalize(frame->sunDirAndIntensity.xyz), frame->sunColorAndSkyFallback.rgb, frame->sunColorAndSkyFallback.w);
        outputHdrTexture[pixelCoord] = float4(sky, 1.0);
        return;
    }

    uint isPhase2 = (rawMeshletID >> 31u) & 1u;
    uint meshletID = rawMeshletID & 0x7FFFFFFFu;

    // 2. Fast Meshlet Cluster & Hi-Z Two-Phase Debug Modes
    if (frame->debugMode == 1u) {
        outputHdrTexture[pixelCoord] = float4(GetMeshletDebugColor(meshletID), 1.0);
        return;
    }
    if (frame->debugMode == 10u) {
        float3 phaseColor = (isPhase2 != 0u) ? float3(0.95, 0.15, 0.85) : float3(0.15, 0.85, 0.25);
        outputHdrTexture[pixelCoord] = float4(phaseColor, 1.0);
        return;
    }

    // 3. Fetch Meshlet, Triangle, and Dual-Stream Vertex Data via BDA
    Meshlet* meshlets = (Meshlet*)frame->meshletsAddr;
    Meshlet meshlet = meshlets[meshletID];
    uint materialIndex = meshlet.GetMaterialIndex();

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

    // 4. Analytical Perspective-Correct Barycentrics + Screen-Space Partial Derivatives
    float4 p0 = mul(frame->viewProj, float4(pos0, 1.0));
    float4 p1 = mul(frame->viewProj, float4(pos1, 1.0));
    float4 p2 = mul(frame->viewProj, float4(pos2, 1.0));

    BarycentricDeriv bary = ComputeAnalyticalBarycentrics(p0, p1, p2, pixelCenter, extent);

    if (frame->debugMode == 3u) {
        outputHdrTexture[pixelCoord] = float4(saturate(bary.lambda), 1.0);
        return;
    }

    // 5. Interpolate World Position, UVs (+ analytical ddx/ddy), Normal (+ dNdx/dNdy), and Tangent
    float3 worldPos = Interpolate3(pos0, pos1, pos2, bary.lambda);
    float3 V = normalize(frame->cameraPosAndExposure.xyz - worldPos);

    float2 uv    = Interpolate2(a0.uv, a1.uv, a2.uv, bary.lambda);
    float2 dUVdx = Interpolate2(a0.uv, a1.uv, a2.uv, bary.ddx);
    float2 dUVdy = Interpolate2(a0.uv, a1.uv, a2.uv, bary.ddy);

    float3 n0 = OctDecode(a0.octNormal, false);
    float3 n1 = OctDecode(a1.octNormal, false);
    float3 n2 = OctDecode(a2.octNormal, false);
    float3 interpN = normalize(Interpolate3(n0, n1, n2, bary.lambda));
    float3 dNdx = Interpolate3(n0, n1, n2, bary.ddx);
    float3 dNdy = Interpolate3(n0, n1, n2, bary.ddy);

    float3 t0 = OctDecode(a0.octTangentAndSign, true);
    float3 t1 = OctDecode(a1.octTangentAndSign, true);
    float3 t2 = OctDecode(a2.octTangentAndSign, true);
    float3 interpT = normalize(Interpolate3(t0, t1, t2, bary.lambda));
    float tanSign = DecodeTangentSign(a0.octTangentAndSign);

    // 6. Fetch Material & Apply KHR_texture_transform (R * S Jacobian on dUVdx/dUVdy)
    GpuMaterial* materials = (GpuMaterial*)frame->materialsAddr;
    GpuMaterial mat = materials[materialIndex];

    // Flip geometric normal for double-sided backfaces
    if ((mat.flags & k_MaterialFlagDoubleSided) != 0u && dot(interpN, V) < 0.0) {
        interpN = -interpN;
    }

    ApplyTextureTransform(uv, dUVdx, dUVdy, mat.uvOffset, mat.uvScale, mat.uvRotation);

    // 7. Sample Bindless Material Textures with Analytical Gradients (skip unused normal/emissive fetches)
    float4 baseSample = SampleBindless2DGrad(mat.baseColorTexIdx, mat.samplerIdx, uv, dUVdx, dUVdy);
    float4 ormSample  = SampleBindless2DGrad(mat.ormTexIdx,       mat.samplerIdx, uv, dUVdx, dUVdy);

    float3x3 TBN = BuildTBN(interpN, interpT, tanSign);
    float3 shadedNormal = interpN;
    if (mat.normalTexIdx != k_FallbackNormalUnorm) {
        float4 normSample = SampleBindless2DGrad(mat.normalTexIdx, mat.samplerIdx, uv, dUVdx, dUVdy);
        bool isBC5 = (mat.flags & k_MaterialFlagNormalMapIsBC5) != 0u;
        float3 tsNormal = DecodeNormalMap(normSample, mat.normalScale, isBC5);
        shadedNormal = normalize(mul(tsNormal, TBN));
    }

    float3 emissiveColor = float3(0.0);
    if (any(mat.emissiveFactor > 0.0)) {
        float4 emisSample = SampleBindless2DGrad(mat.emissiveTexIdx, mat.samplerIdx, uv, dUVdx, dUVdy);
        emissiveColor = emisSample.rgb * mat.emissiveFactor;
    }

    // 8. Debug Modes (2: Normals, 4: Albedo, 5: ORM, 6: Mip-LOD Heatmap, 7: Tangent/Bitangent)
    if (frame->debugMode == 2u) {
        outputHdrTexture[pixelCoord] = float4(shadedNormal * 0.5 + 0.5, 1.0);
        return;
    }
    if (frame->debugMode == 4u) {
        outputHdrTexture[pixelCoord] = float4(baseSample.rgb * mat.baseColorFactor.rgb, 1.0);
        return;
    }
    if (frame->debugMode == 5u) {
        float ao = lerp(1.0, ormSample.r, mat.occlusionStrength);
        float rough = saturate(ormSample.g * mat.roughnessFactor);
        float metal = saturate(ormSample.b * mat.metallicFactor);
        outputHdrTexture[pixelCoord] = float4(ao, rough, metal, 1.0);
        return;
    }
    if (frame->debugMode == 6u) {
        float2 texSize = GetBindlessTextureSize(mat.baseColorTexIdx);
        float2 dxTex = dUVdx * texSize;
        float2 dyTex = dUVdy * texSize;
        float rho = max(dot(dxTex, dxTex), dot(dyTex, dyTex));
        float lod = max(0.0, 0.5 * log2(max(rho, 1e-8)));
        outputHdrTexture[pixelCoord] = float4(GetMipHeatmapColor(lod), 1.0);
        return;
    }
    if (frame->debugMode == 7u) {
        outputHdrTexture[pixelCoord] = float4(TBN[0] * 0.5 + 0.5, 1.0);
        return;
    }

    // 9. Assemble PBR Surface (with Geometric Specular AA & Dielectric F0 from IOR)
    PbrSurface s;
    s.albedo = baseSample.rgb * mat.baseColorFactor.rgb;
    s.normal = shadedNormal;
    s.geometricNormal = interpN;
    s.emissive = emissiveColor;
    s.metallic = saturate(ormSample.b * mat.metallicFactor);
    float baseRoughness = max(saturate(ormSample.g * mat.roughnessFactor), 0.045);
    s.roughness = max(ApplyGeometricSpecularAA(baseRoughness, dNdx, dNdy), 0.045);
    s.occlusion = lerp(1.0, ormSample.r, mat.occlusionStrength);

    float iorTerm = (mat.ior - 1.0) / max(mat.ior + 1.0, 1e-4);
    float dielectricF0 = iorTerm * iorTerm;
    s.f0 = lerp(float3(dielectricF0), s.albedo, s.metallic);

    if ((mat.flags & k_MaterialFlagUnlit) != 0u) {
        outputHdrTexture[pixelCoord] = float4(s.albedo + s.emissive, 1.0);
        return;
    }

    // Sample precomputed 128x128 GGX DFG LUT
    float NdotV = max(dot(s.normal, V), 1e-4);
    float2 dfg = SampleBindless2DLevel(frame->dfgLutTexIdx, k_SamplerLinearClampNoMips, float2(NdotV, s.roughness), 0.0).rg;

    // 10. Debug Mode 8: White Furnace Energy-Conservation Test (unit white env + white albedo)
    if (frame->debugMode == 8u) {
        s.albedo = float3(1.0, 1.0, 1.0);
        s.occlusion = 1.0;
        s.f0 = lerp(float3(0.04), float3(1.0), s.metallic);
        float3 furnace = EvaluateSplitSumIBL(s, V, dfg, float3(1.0), float3(1.0));
        outputHdrTexture[pixelCoord] = float4(furnace, 1.0);
        return;
    }

    // 11. Direct Sun Light + Multi-Scattering Split-Sum IBL (Pure Linear HDR Output)
    float3 sunDir = normalize(frame->sunDirAndIntensity.xyz);
    float3 sunRadiance = frame->sunColorAndSkyFallback.rgb * frame->sunDirAndIntensity.w;
    float3 directLight = EvaluateDirectPBR(s, V, sunDir, sunRadiance, dfg);

    float3 R = reflect(-V, s.normal);
    float skyInt = frame->sunColorAndSkyFallback.w;
    float3 irradiance = EvaluateProceduralPrefilteredEnv(s.normal, 1.0, sunDir, frame->sunColorAndSkyFallback.rgb, skyInt);
    float3 prefilteredSpec = EvaluateProceduralPrefilteredEnv(R, s.roughness, sunDir, frame->sunColorAndSkyFallback.rgb, skyInt);
    float3 indirectLight = EvaluateSplitSumIBL(s, V, dfg, irradiance, prefilteredSpec);

    float3 linearHdr = directLight + indirectLight + s.emissive;
    outputHdrTexture[pixelCoord] = float4(linearHdr, 1.0);
}
