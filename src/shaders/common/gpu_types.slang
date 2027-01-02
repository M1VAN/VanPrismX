module gpu_types;

public static const uint k_MaterialFlagAlphaMask      = 1u << 0;
public static const uint k_MaterialFlagDoubleSided    = 1u << 1;
public static const uint k_MaterialFlagUnlit          = 1u << 2;
public static const uint k_MaterialFlagNormalMapIsBC5 = 1u << 3;

public static const uint k_MeshletFlagAlphaMask       = 1u << 0;
public static const uint k_MeshletFlagDoubleSided     = 1u << 1;

public static const uint k_HiZFlagEnableHiZ           = 1u << 0;
public static const uint k_HiZFlagEnableTwoPhase      = 1u << 1;
public static const uint k_HiZFlagHistoryValid        = 1u << 2;
public static const uint k_HiZFlagIsPhase2            = 1u << 3;

public static const uint k_RtFlagEnableShadows        = 1u << 0;
public static const uint k_RtFlagEnableSoftSun        = 1u << 1;
public static const uint k_RtFlagEnableTerminatorFix  = 1u << 2;
public static const uint k_RtFlagDebugMaskHeatmap     = 1u << 3;

public static const uint k_MaxMeshWorkGroupCountX     = 65535u;

public struct VertexPosition {
    public float3 position;
};

public struct VertexAttribute {
    public float2 uv;
    public uint octNormal;
    public uint octTangentAndSign;
};

public struct Meshlet {
    public uint vertexOffset;
    public uint triangleOffset;
    public uint packedCountsAndMaterial; // [vertexCount:8 | triangleCount:8 | materialIndex:16]
    public uint flags;

    public uint GetVertexCount() { return packedCountsAndMaterial & 0xFFu; }
    public uint GetTriangleCount() { return (packedCountsAndMaterial >> 8u) & 0xFFu; }
    public uint GetMaterialIndex() { return (packedCountsAndMaterial >> 16u) & 0xFFFFu; }
};

// 96-byte GPU PBR Material (matches src/renderer/scene/gpu_material.h under -fvk-use-scalar-layout)
public struct GpuMaterial {
    public float4 baseColorFactor;
    public float3 emissiveFactor;
    public float metallicFactor;
    public float roughnessFactor;
    public float normalScale;
    public float occlusionStrength;
    public float alphaCutoff;
    public uint baseColorTexIdx;
    public uint normalTexIdx;
    public uint ormTexIdx;
    public uint emissiveTexIdx;
    public float2 uvOffset;
    public float2 uvScale;
    public float uvRotation;
    public uint samplerIdx;
    public float ior;
    public uint flags;
};

// 848-byte per-frame uniform block (matches src/renderer/scene/frame_uniforms.h, 1024 B ring slot stride)
public struct GpuFrameUniforms {
    public float4x4 viewProj;
    public float4x4 invViewProj;
    public float4x4 modelMatrix;

    public float4 cameraPosAndExposure;
    public float4 sunDirAndIntensity;
    public float4 sunColorAndSkyFallback;
    public float4 shIrradiance[7];

    public uint64_t vertexPositionsAddr;
    public uint64_t vertexAttributesAddr;
    public uint64_t meshletsAddr;
    public uint64_t meshletVerticesAddr;
    public uint64_t meshletTrianglesAddr;
    public uint64_t meshletBoundsAddr;
    public uint64_t materialsAddr;
    public uint64_t cullingParamsAddr;
    public uint64_t cullingOutputAddr;

    public uint dfgLutTexIdx;
    public uint prefilteredEnvCubemapIdx;
    public uint debugMode;
    public uint toneMapMode;
    public uint totalMeshlets;
    public uint opaqueMeshletCount;
    public uint maskMeshletCount;
    public float time;

    public uint _pad0;
    public uint _pad1;

    public float4x4 view;
    public float4x4 prevView;
    public float4x4 prevViewProj;
    public float4 projParams;
    public float4 prevProjParams;
    public uint4 hizParams;
    public uint64_t visibleOpaqueIdsAddr;
    public uint64_t visibleMaskIdsAddr;
    public uint64_t phase2CandidatesAddr;
    public uint hizFlags;
    public uint _pad2;

    public uint64_t rtIndicesAddr;
    public uint64_t rtTriMaterialAddr;
    public uint opaqueTriangleCount;
    public uint rtFlags;
    public float sunAngularRadiusRad;
    public uint frameIndex;

    public uint64_t emissiveTrianglesAddr;
    public uint64_t emissiveCdfAddr;
    public uint64_t hdriSatRectsAddr;
    public uint64_t hdriSplitTreeAddr;
    public uint emissiveTriangleCount;
    public uint restirReuseTexIdx[3];
    public float totalEmissiveFlux;
    public float hashGridMinCellSize;
    public uint64_t hashGridAccumAddr;
    public uint64_t hashGridResolvedAddr;
    public uint _pad3[2];
};

public static const uint k_RtFlagEnableRestirDi      = 1u << 4;
public static const uint k_RtFlagEnableHdriLights    = 1u << 5;
public static const uint k_RtFlagEnableRtgi          = 1u << 6;
public static const uint k_RtFlagEnableHashGrid      = 1u << 7;

public static const uint k_RestirLightNone = 0xFFFFFFFEu;
public static const uint k_RestirLightHdri = 0xFFFFFFFFu;

// 64-byte emissive triangle descriptor (matches src/renderer/scene/gpu_restir_types.h)
public struct GpuEmissiveTriangle {
    public float3 p0;
    public float area;
    public float3 p1;
    public uint materialIdx;
    public float3 p2;
    public float flux;
    public float3 radiance;
    public uint _pad;
};

// 32-byte presampled light tile entry (matches src/renderer/scene/gpu_restir_types.h)
public struct GpuPresampledLight {
    public float3 positionOrDir;
    public float invPdf;
    public float3 radiance;
    public uint lightIndex;
};

// 64-byte cache-line-aligned ReSTIR DI reservoir (matches src/renderer/scene/gpu_restir_types.h)
public struct GpuDiReservoir {
    public float3 targetPosOrDir;
    public uint lightIndex;
    public float3 radiance;
    public float weightSum;
    public float3 rgbVectorWeight;
    public float W;
    public uint M;
    public uint randomSeed;
    public uint octLightNormal;
    public float targetPdf;
};

// 32-byte world-space Spatial Hash Grid accumulation cell (matches src/renderer/scene/gpu_hash_grid.h)
public struct GpuHashGridAccumCell {
    public uint keyLo;
    public uint keyHi;
    public uint accumR;
    public uint accumG;
    public uint accumB;
    public uint sampleCount;
    public uint lastUsedFrame;
    public uint _pad;
};

// 32-byte world-space Spatial Hash Grid resolved EMA cell (matches src/renderer/scene/gpu_hash_grid.h)
public struct GpuHashGridResolvedCell {
    public uint keyLo;
    public uint keyHi;
    public float3 radiance;
    public uint sampleCount;
    public uint lastUsedFrame;
    public uint _pad;
};

// 32-byte GPU-only atomic counters shared between Compute Culler, Finalize, and Direct Mesh Shaders
public struct GpuCullCounters {
    public uint phase1VisibleOpaque;  // Slot 0
    public uint phase1VisibleMask;    // Slot 1
    public uint phase2CandidateCount; // Slot 2
    public uint phase2VisibleOpaque;  // Slot 3
    public uint phase2VisibleMask;    // Slot 4
    public uint _pad0;
    public uint _pad1;
    public uint _pad2;
};

public struct MeshletBounds {
    public float3 center;
    public float radius;
    public float3 coneAxis;
    public float coneCutoff;
};

public struct GpuCullingParams {
    public float4 frustumPlanes[6];
    public float4 cameraPos;
    public float4 _pad;
};

// 64-byte per-frame culling telemetry (matches src/renderer/scene/meshlet_culler.h)
public struct GpuCullingOutputs {
    public uint visibleMeshlets; // Offset 0  (finalVisible = phase1Visible + phase2Rescued)
    public uint frustumCulled;   // Offset 4
    public uint coneCulled;      // Offset 8
    public uint phase1Occluded;  // Offset 12
    public uint phase1Visible;   // Offset 16
    public uint phase2Rescued;   // Offset 20
    public uint _pad[10];        // Offset 24..63 -> 64 bytes
};

public struct MeshletPushConstants {
    public uint64_t frameUniformsAddr;
    public uint64_t cullCountersAddr;
    public uint counterSlot; // GpuCullCounters index: 0=P1 Opaque, 1=P1 Mask, 3=P2 Opaque, 4=P2 Mask
    public uint isMaskPass;  // 0=visibleOpaqueIdsAddr, 1=visibleMaskIdsAddr
    public uint isPhase2;    // 0=Phase 1, 1=Phase 2
    public uint _pad;
};
