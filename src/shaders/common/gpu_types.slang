module gpu_types;

public static const uint k_MaterialFlagAlphaMask      = 1u << 0;
public static const uint k_MaterialFlagDoubleSided    = 1u << 1;
public static const uint k_MaterialFlagUnlit          = 1u << 2;
public static const uint k_MaterialFlagNormalMapIsBC5 = 1u << 3;

public static const uint k_MeshletFlagAlphaMask       = 1u << 0;
public static const uint k_MeshletFlagDoubleSided     = 1u << 1;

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

// 464-byte per-frame uniform block (matches src/renderer/scene/frame_uniforms.h)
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
};
