// VanPrismX - Dedicated Inline Ray-Traced Sun Shadow Pass (R8_UNORM, [numthreads(8,8,1)])
import common.gpu_types;
import common.barycentrics;
import common.z_sampling;
import common.rt_shadow;

struct ShadowRayPushConstants {
    uint64_t frameUniformsAddr;
    uint2 screenExtent;
    float terminatorStrength;
    uint _pad;
};

[[vk::push_constant]]
ShadowRayPushConstants pushConstants;

// Set 0: BindlessHeap (for MASK alpha-cutout sampling)
// Set 1: Push Descriptors (visibilityTexture, outputShadowMask, g_tlas)
[[vk::binding(0, 1)]]
Texture2D<uint2> visibilityTexture;

[[vk::binding(1, 1)]]
RWTexture2D<float> outputShadowMask;

[[vk::binding(2, 1)]]
RaytracingAccelerationStructure g_tlas;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 pixelCoord = dispatchThreadID.xy;
    if (pixelCoord.x >= pushConstants.screenExtent.x || pixelCoord.y >= pushConstants.screenExtent.y) {
        return;
    }

    uint2 vis = visibilityTexture[pixelCoord];
    uint rawMeshletID = vis.x;
    uint primitiveID = vis.y;

    // Sky sentinel -> unoccluded (1.0)
    if (rawMeshletID == 0xFFFFFFFFu || primitiveID == 0xFFFFFFFFu) {
        outputShadowMask[pixelCoord] = 1.0;
        return;
    }

    GpuFrameUniforms* frame = (GpuFrameUniforms*)pushConstants.frameUniformsAddr;
    uint meshletID = rawMeshletID & 0x7FFFFFFFu;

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

    float2 extent = float2(pushConstants.screenExtent);
    float2 pixelCenter = float2(pixelCoord) + float2(0.5, 0.5);
    BarycentricDeriv bary = ComputeAnalyticalBarycentrics(p0, p1, p2, pixelCenter, extent);

    float3 worldPos = Interpolate3(pos0, pos1, pos2, bary.lambda);
    float3 V = normalize(frame->cameraPosAndExposure.xyz - worldPos);

    float3 n0 = OctDecode(attrs[gIdx0].octNormal, false);
    float3 n1 = OctDecode(attrs[gIdx1].octNormal, false);
    float3 n2 = OctDecode(attrs[gIdx2].octNormal, false);
    float3 interpN = normalize(Interpolate3(n0, n1, n2, bary.lambda));

    // Flat geometric face normal (never offset along interpN or shadow acne occurs at grazing angles).
    float3 rawCross = cross(pos1 - pos0, pos2 - pos0);
    float crossLenSq = dot(rawCross, rawCross);
    float3 faceN = (crossLenSq > 1e-12) ? (rawCross * rsqrt(crossLenSq)) : interpN;

    GpuMaterial* materials = (GpuMaterial*)frame->materialsAddr;
    GpuMaterial mat = materials[meshlet.GetMaterialIndex()];
    if ((mat.flags & k_MaterialFlagDoubleSided) != 0u && dot(faceN, V) < 0.0) {
        faceN = -faceN;
        interpN = -interpN;
        n0 = -n0;
        n1 = -n1;
        n2 = -n2;
    }

    float3 sunDir = normalize(frame->sunDirAndIntensity.xyz);
    float sinSun = sin(frame->sunAngularRadiusRad);

    // Soft-sun-aware backlit early-out (skips ~40-50% of shadow rays without clipping grazing penumbras).
    if (dot(interpN, sunDir) <= -sinSun && dot(faceN, sunDir) <= -sinSun) {
        outputShadowMask[pixelCoord] = 0.0;
        return;
    }

    float3 rayDir = sunDir;
    if ((frame->rtFlags & k_RtFlagEnableSoftSun) != 0u && frame->sunAngularRadiusRad > 0.0) {
        uint zIdx = ComputeTemporalZIndex(pixelCoord, frame->frameIndex);
        // Fixed per-effect seed preserves Z++ temporal stratification across frames.
        float2 u = Sobol2D(zIdx, 0x517CC1B7u);
        float2 disk = ConcentricSampleDisk(u) * tan(frame->sunAngularRadiusRad);
        float3 t, b;
        BuildOrthonormalBasis(sunDir, t, b);
        rayDir = normalize(sunDir + disk.x * t + disk.y * b);
    }

    float3 origin = worldPos;
    if ((frame->rtFlags & k_RtFlagEnableTerminatorFix) != 0u && pushConstants.terminatorStrength > 0.0) {
        origin = ApplyShadowTerminatorFix(origin, pos0, pos1, pos2, n0, n1, n2, bary.lambda, pushConstants.terminatorStrength);
    }
    origin = OffsetRayOrigin(origin, faceN);

    uint proceedIters = 0u;
    float visibility = TraceSunShadowRay(g_tlas, frame, origin, rayDir, 10000.0, proceedIters);

    if ((frame->rtFlags & k_RtFlagDebugMaskHeatmap) != 0u) {
        outputShadowMask[pixelCoord] = saturate(float(proceedIters) / 16.0);
    } else {
        outputShadowMask[pixelCoord] = visibility;
    }
}
