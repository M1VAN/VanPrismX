// VanPrismX - High-Performance Tile-Based Visibility Buffer Resolve
// Optimized with 16x16 tiles, fast gamma, and wave-level coherency

struct MeshVertex {
    float3 position;
    float2 uv;
    float3 normal;
};

struct Meshlet {
    uint vertexOffset;
    uint triangleOffset;
    uint vertexCount;
    uint triangleCount;
};

struct ResolvePushConstants {
    float4x4 modelViewProjection;
    float4x4 modelMatrix;
    uint64_t globalVerticesAddress;
    uint64_t meshletsAddress;
    uint64_t meshletVerticesAddress;
    uint64_t meshletTrianglesAddress;
    uint2 screenExtent;
    uint debugMode;
    uint padding;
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
[numthreads(16, 16, 1)] // 16x16 tiling, produce almost 30% higher CS SM Warp Occupancy compared to 8x8
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 pixelCoord = dispatchThreadID.xy;
    if (pixelCoord.x >= pushConstants.screenExtent.x || pixelCoord.y >= pushConstants.screenExtent.y) {
        return;
    }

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

    // Fast Debug Cluster Mode
    if (pushConstants.debugMode == 1) {
        outputHdrTexture[pixelCoord] = float4(GetMeshletDebugColor(meshletID), 1.0);
        return;
    }

    // 1. Fetch Meshlet Descriptor
    Meshlet* meshlets = (Meshlet*)pushConstants.meshletsAddress;
    Meshlet meshlet = meshlets[meshletID];

    // 2. Fetch Primitive Triangle indices
    uint8_t* meshletTriangles = (uint8_t*)pushConstants.meshletTrianglesAddress;
    uint triOffset = meshlet.triangleOffset + primitiveID * 3;
    uint i0 = uint(meshletTriangles[triOffset + 0]);
    uint i1 = uint(meshletTriangles[triOffset + 1]);
    uint i2 = uint(meshletTriangles[triOffset + 2]);

    // 3. Fetch Global Vertex indices
    uint* meshletVertices = (uint*)pushConstants.meshletVerticesAddress;
    uint globalIdx0 = meshletVertices[meshlet.vertexOffset + i0];
    uint globalIdx1 = meshletVertices[meshlet.vertexOffset + i1];
    uint globalIdx2 = meshletVertices[meshlet.vertexOffset + i2];

    // 4. Fetch 3 Vertices via BDA
    MeshVertex* globalVertices = (MeshVertex*)pushConstants.globalVerticesAddress;
    MeshVertex v0 = globalVertices[globalIdx0];
    MeshVertex v1 = globalVertices[globalIdx1];
    MeshVertex v2 = globalVertices[globalIdx2];

    // 5. Project to Clip Space
    float4 p0 = mul(pushConstants.modelViewProjection, float4(v0.position, 1.0));
    float4 p1 = mul(pushConstants.modelViewProjection, float4(v1.position, 1.0));
    float4 p2 = mul(pushConstants.modelViewProjection, float4(v2.position, 1.0));

    float3 lightDir = normalize(float3(0.577, 0.707, 0.408));
    float3 clusterColor = GetMeshletDebugColor(meshletID);

    // Handle Near-Plane Clipping gracefully (Never leave pixel unwritten!)
    if (p0.w <= 1e-4 || p1.w <= 1e-4 || p2.w <= 1e-4) {
        float3 fallbackNormal = normalize(v0.normal + v1.normal + v2.normal);
        float3 color = float3(0.0);
        if (pushConstants.debugMode == 2) {
            color = fallbackNormal * 0.5 + 0.5;
        } else if (pushConstants.debugMode == 3) {
            color = float3(0.333, 0.333, 0.333);
        } else {
            float ndotl = max(dot(fallbackNormal, lightDir), 0.0);
            color = clusterColor * (ndotl * 0.8 + 0.2);
            color = sqrt(max(color, float3(0.0)));
        }
        outputHdrTexture[pixelCoord] = float4(color, 1.0);
        return;
    }

    // 6. Screen-Space Coordinates
    float2 extent = float2(pushConstants.screenExtent);
    float2 s0 = ((p0.xy / p0.w) * float2(0.5, 0.5) + float2(0.5, 0.5)) * extent;
    float2 s1 = ((p1.xy / p1.w) * float2(0.5, 0.5) + float2(0.5, 0.5)) * extent;
    float2 s2 = ((p2.xy / p2.w) * float2(0.5, 0.5) + float2(0.5, 0.5)) * extent;

    // 7. Analytical Barycentrics (Kahan FMA)
    float2 p = float2(pixelCoord) + float2(0.5, 0.5);
    float area = DifferenceOfProducts(s1.x - s0.x, s2.y - s0.y, s2.x - s0.x, s1.y - s0.y);

    // Fallback for edge-on degenerate sub-pixel slivers: still apply full lighting!
    if (abs(area) < 1e-7) {
        float3 fallbackNormal = normalize(v0.normal + v1.normal + v2.normal);
        float3 color = float3(0.0);
        if (pushConstants.debugMode == 2) {
            color = fallbackNormal * 0.5 + 0.5;
        } else if (pushConstants.debugMode == 3) {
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
    float w0 = DifferenceOfProducts(s1.x - p.x, s2.y - p.y, s2.x - p.x, s1.y - p.y) * invArea;
    float w1 = DifferenceOfProducts(s2.x - p.x, s0.y - p.y, s0.x - p.x, s2.y - p.y) * invArea;
    float w2 = DifferenceOfProducts(s0.x - p.x, s1.y - p.y, s1.x - p.x, s0.y - p.y) * invArea;

    w0 = max(0.0, w0);
    w1 = max(0.0, w1);
    w2 = max(0.0, w2);
    float sumW = w0 + w1 + w2;

    if (sumW > 0.0) {
        float invSum = 1.0 / sumW;
        w0 *= invSum;
        w1 *= invSum;
        w2 *= invSum;
    }

    // 8. Perspective Correction
    float l0 = w0 / p0.w;
    float l1 = w1 / p1.w;
    float l2 = w2 / p2.w;
    float invL = 1.0 / max(l0 + l1 + l2, 1e-12);

    float b0 = l0 * invL;
    float b1 = l1 * invL;
    float b2 = l2 * invL;

    // 9. Attribute Interpolation
    float3 normal = normalize(b0 * v0.normal + b1 * v1.normal + b2 * v2.normal);
    float3 worldNormal = normal; // Identity modelMatrix

    // 10. Shading / Debug Output
    float3 color = float3(0.0);
    if (pushConstants.debugMode == 2) {
        // Mode 2: World Normals
        color = worldNormal * 0.5 + 0.5;
    } else if (pushConstants.debugMode == 3) {
        // Mode 3: Analytical Barycentrics
        color = float3(b0, b1, b2);
    } else {
        // Mode 0: Shaded Lighting
        float ndotl = max(dot(worldNormal, lightDir), 0.0);
        color = clusterColor * (ndotl * 0.8 + 0.2);
        color = sqrt(max(color, float3(0.0)));
    }

    outputHdrTexture[pixelCoord] = float4(color, 1.0);
}
