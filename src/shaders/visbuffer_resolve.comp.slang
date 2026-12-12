// VanPrismX - High-Performance Tile-Based Visibility Buffer Resolve
// Dual-stream geometry + GpuFrameUniforms BDA (upgraded to full modular PBR in Sub-Phase 2.2d)

struct VertexPosition {
    float3 position;
};

struct VertexAttribute {
    float2 uv;
    uint octNormal;
    uint octTangentAndSign;
};

struct Meshlet {
    uint vertexOffset;
    uint triangleOffset;
    uint packedCountsAndMaterial;
    uint flags;
};

struct GpuFrameUniforms {
    float4x4 viewProj;
    float4x4 invViewProj;
    float4x4 modelMatrix;

    float4 cameraPosAndExposure;
    float4 sunDirAndIntensity;
    float4 sunColorAndSkyFallback;
    float4 shIrradiance[7];

    uint64_t vertexPositionsAddr;
    uint64_t vertexAttributesAddr;
    uint64_t meshletsAddr;
    uint64_t meshletVerticesAddr;
    uint64_t meshletTrianglesAddr;
    uint64_t meshletBoundsAddr;
    uint64_t materialsAddr;
    uint64_t cullingParamsAddr;
    uint64_t cullingOutputAddr;

    uint dfgLutTexIdx;
    uint prefilteredEnvCubemapIdx;
    uint debugMode;
    uint toneMapMode;
    uint totalMeshlets;
    uint opaqueMeshletCount;
    uint maskMeshletCount;
    float time;

    uint _pad0;
    uint _pad1;
};

struct ResolvePushConstants {
    uint64_t frameUniformsAddr;
    uint2 screenExtent;
};

[[vk::push_constant]]
ResolvePushConstants pushConstants;

[[vk::binding(0, 0)]]
Texture2D<uint2> visibilityTexture;

[[vk::binding(1, 0)]]
RWTexture2D<float4> outputHdrTexture;

float DifferenceOfProducts(float a, float b, float c, float d) {
    float cd = c * d;
    float err = fma(-c, d, cd);
    float dop = fma(a, b, -cd);
    return dop + err;
}

float3 OctDecodeNormal(uint packed) {
    int ix = int(packed << 16u) >> 16;
    int iy = int(packed) >> 16;
    float2 e = float2(float(ix), float(iy)) * (1.0 / 32767.0);
    float3 v = float3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        float2 s = float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * s;
    }
    return normalize(v);
}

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

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 pixelCoord = dispatchThreadID.xy;
    if (pixelCoord.x >= pushConstants.screenExtent.x || pixelCoord.y >= pushConstants.screenExtent.y) {
        return;
    }

    GpuFrameUniforms* frame = (GpuFrameUniforms*)pushConstants.frameUniformsAddr;

    uint2 vis = visibilityTexture[pixelCoord];
    uint meshletID = vis.x;
    uint primitiveID = vis.y;

    // Fast Sky Check
    if (meshletID == 0xFFFFFFFF || primitiveID == 0xFFFFFFFF) {
        float v = float(pixelCoord.y) / float(pushConstants.screenExtent.y);
        float3 skyColor = lerp(float3(0.08, 0.08, 0.12), float3(0.02, 0.02, 0.04), v);
        outputHdrTexture[pixelCoord] = float4(skyColor, 1.0);
        return;
    }

    if (frame->debugMode == 1) {
        outputHdrTexture[pixelCoord] = float4(GetMeshletDebugColor(meshletID), 1.0);
        return;
    }

    Meshlet* meshlets = (Meshlet*)frame->meshletsAddr;
    Meshlet meshlet = meshlets[meshletID];

    uint8_t* meshletTriangles = (uint8_t*)frame->meshletTrianglesAddr;
    uint triOffset = meshlet.triangleOffset + primitiveID * 3u;
    uint i0 = uint(meshletTriangles[triOffset + 0u]);
    uint i1 = uint(meshletTriangles[triOffset + 1u]);
    uint i2 = uint(meshletTriangles[triOffset + 2u]);

    uint* meshletVertices = (uint*)frame->meshletVerticesAddr;
    uint globalIdx0 = meshletVertices[meshlet.vertexOffset + i0];
    uint globalIdx1 = meshletVertices[meshlet.vertexOffset + i1];
    uint globalIdx2 = meshletVertices[meshlet.vertexOffset + i2];

    VertexPosition* positions = (VertexPosition*)frame->vertexPositionsAddr;
    VertexAttribute* attrs = (VertexAttribute*)frame->vertexAttributesAddr;

    float3 pos0 = positions[globalIdx0].position;
    float3 pos1 = positions[globalIdx1].position;
    float3 pos2 = positions[globalIdx2].position;

    float3 n0 = OctDecodeNormal(attrs[globalIdx0].octNormal);
    float3 n1 = OctDecodeNormal(attrs[globalIdx1].octNormal);
    float3 n2 = OctDecodeNormal(attrs[globalIdx2].octNormal);

    float4 p0 = mul(frame->viewProj, float4(pos0, 1.0));
    float4 p1 = mul(frame->viewProj, float4(pos1, 1.0));
    float4 p2 = mul(frame->viewProj, float4(pos2, 1.0));

    float3 lightDir = normalize(frame->sunDirAndIntensity.xyz);
    float3 clusterColor = GetMeshletDebugColor(meshletID);

    if (p0.w <= 1e-4 || p1.w <= 1e-4 || p2.w <= 1e-4) {
        float3 fallbackNormal = normalize(n0 + n1 + n2);
        float3 color = float3(0.0);
        if (frame->debugMode == 2) {
            color = fallbackNormal * 0.5 + 0.5;
        } else if (frame->debugMode == 3) {
            color = float3(0.333, 0.333, 0.333);
        } else {
            float ndotl = max(dot(fallbackNormal, lightDir), 0.0);
            color = clusterColor * (ndotl * 0.8 + 0.2);
            color = sqrt(max(color, float3(0.0)));
        }
        outputHdrTexture[pixelCoord] = float4(color, 1.0);
        return;
    }

    float2 extent = float2(pushConstants.screenExtent);
    float2 s0 = ((p0.xy / p0.w) * float2(0.5, 0.5) + float2(0.5, 0.5)) * extent;
    float2 s1 = ((p1.xy / p1.w) * float2(0.5, 0.5) + float2(0.5, 0.5)) * extent;
    float2 s2 = ((p2.xy / p2.w) * float2(0.5, 0.5) + float2(0.5, 0.5)) * extent;

    float2 p = float2(pixelCoord) + float2(0.5, 0.5);
    float area = DifferenceOfProducts(s1.x - s0.x, s2.y - s0.y, s2.x - s0.x, s1.y - s0.y);

    if (abs(area) < 1e-7) {
        float3 fallbackNormal = normalize(n0 + n1 + n2);
        float3 color = float3(0.0);
        if (frame->debugMode == 2) {
            color = fallbackNormal * 0.5 + 0.5;
        } else if (frame->debugMode == 3) {
            color = float3(0.333, 0.333, 0.333);
        } else {
            float ndotl = max(dot(fallbackNormal, lightDir), 0.0);
            color = clusterColor * (ndotl * 0.8 + 0.2);
            color = sqrt(max(color, float3(0.0)));
        }
        outputHdrTexture[pixelCoord] = float4(color, 1.0);
        return;
    }

    float invArea = 1.0 / area;
    float w0 = max(0.0, DifferenceOfProducts(s1.x - p.x, s2.y - p.y, s2.x - p.x, s1.y - p.y) * invArea);
    float w1 = max(0.0, DifferenceOfProducts(s2.x - p.x, s0.y - p.y, s0.x - p.x, s2.y - p.y) * invArea);
    float w2 = max(0.0, DifferenceOfProducts(s0.x - p.x, s1.y - p.y, s1.x - p.x, s0.y - p.y) * invArea);
    float sumW = w0 + w1 + w2;
    if (sumW > 0.0) {
        float invSum = 1.0 / sumW;
        w0 *= invSum;
        w1 *= invSum;
        w2 *= invSum;
    }

    float l0 = w0 / p0.w;
    float l1 = w1 / p1.w;
    float l2 = w2 / p2.w;
    float invL = 1.0 / max(l0 + l1 + l2, 1e-12);

    float b0 = l0 * invL;
    float b1 = l1 * invL;
    float b2 = l2 * invL;

    float3 worldNormal = normalize(b0 * n0 + b1 * n1 + b2 * n2);

    float3 color = float3(0.0);
    if (frame->debugMode == 2) {
        color = worldNormal * 0.5 + 0.5;
    } else if (frame->debugMode == 3) {
        color = float3(b0, b1, b2);
    } else {
        float ndotl = max(dot(worldNormal, lightDir), 0.0);
        color = clusterColor * (ndotl * 0.8 + 0.2);
        color = sqrt(max(color, float3(0.0)));
    }

    outputHdrTexture[pixelCoord] = float4(color, 1.0);
}
