#pragma once

#include "assets/textures/texture_loader.h"
#include "renderer/scene/gpu_material.h"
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
    uint32_t opaqueMeshletCount = 0;
    uint32_t maskMeshletCount = 0;
    std::vector<GpuMaterial> materials;
    std::vector<BakedTexture> textures;
    std::vector<MaterialTextureRef> textureRefs;
    glm::vec3 boundingCenter{ 0.0f };
    float boundingRadius = 0.0f;
    std::string debugName;
};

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
