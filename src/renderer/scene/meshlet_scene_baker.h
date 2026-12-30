#pragma once

#include "assets/textures/texture_loader.h"
#include "renderer/scene/gpu_material.h"
#include "renderer/scene/gpu_restir_types.h"
#include "renderer/scene/meshlet.h"

#include <glm/glm.hpp>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace vpx::core {
class JobSystem;
} // namespace vpx::core

namespace vpx::assets {
struct GltfModel;
} // namespace vpx::assets

namespace vpx::renderer {

enum class MeshletBakeError : uint8_t {
    GltfLoadingFailed,
    EmptyGeometry
};

[[nodiscard]] std::string_view MeshletBakeErrorToString(MeshletBakeError error) noexcept;

enum class MaterialTextureChannel : uint8_t {
    BaseColor = 0,
    Normal    = 1,
    Orm       = 2,
    Emissive  = 3
};

struct BakedTexture {
    assets::DecodedTexture decoded;
    std::string debugName;
};

struct MaterialTextureRef {
    uint32_t materialIndex = 0;
    MaterialTextureChannel channel = MaterialTextureChannel::BaseColor;
    uint32_t bakedTextureIndex = 0;
};

struct BakedMeshletScene {
    MeshletData meshletData;
    std::vector<uint32_t> rtIndices;       // 3 * totalTriangles, partitioned [0..opaqueTriangleCount*3) OPAQUE, rest MASK
    std::vector<uint32_t> rtTriMaterials;  // (totalTriangles + 1) / 2 packed uint32_t (2 x uint16_t materialIndex per word)
    uint32_t opaqueMeshletCount = 0;
    uint32_t maskMeshletCount = 0;
    uint32_t opaqueTriangleCount = 0;
    uint32_t maskTriangleCount = 0;
    std::vector<GpuEmissiveTriangle> emissiveTriangles;
    std::vector<float> emissiveCdf;        // Normalized cumulative flux CDF [0..1] for O(log N) binary search
    float totalEmissiveFlux = 0.0f;
    std::vector<GpuMaterial> materials;
    std::vector<BakedTexture> textures;
    std::vector<MaterialTextureRef> textureRefs;
    glm::vec3 boundingCenter{ 0.0f };
    float boundingRadius = 0.0f;
    std::string debugName;
};

// Shared helper to emit partitioned RT triangle indices and packed 2x16-bit material IDs from MeshletData.
void BuildRtGeometryIndices(
    const MeshletData& meshletData,
    uint32_t opaqueMeshletCount,
    std::vector<uint32_t>& outRtIndices,
    std::vector<uint32_t>& outRtTriMaterials,
    uint32_t& outOpaqueTris,
    uint32_t& outMaskTris
) noexcept;

// Shared helper to extract emissive triangles and build a normalized flux CDF for ReSTIR DI presampling.
void BuildEmissiveTriangles(
    const MeshletData& meshletData,
    std::span<const GpuMaterial> materials,
    std::vector<GpuEmissiveTriangle>& outTriangles,
    std::vector<float>& outCdf,
    float& outTotalFlux
) noexcept;

// Pure CPU, thread-safe glTF -> meshlet scene baker (no Vulkan/GPU dependencies).
class MeshletSceneBaker final {
public:
    MeshletSceneBaker() = delete;

    [[nodiscard]] static std::expected<BakedMeshletScene, MeshletBakeError>
    BakeFromFile(
        const std::filesystem::path& gltfPath,
        core::JobSystem* jobSystem = nullptr,
        bool allowBlockCompression = true
    ) noexcept;

private:
    static void BakeMaterialsAndTextures(
        const assets::GltfModel& gltfModel,
        core::JobSystem* jobSystem,
        bool allowBlockCompression,
        BakedMeshletScene& outScene
    ) noexcept;
};

} // namespace vpx::renderer
