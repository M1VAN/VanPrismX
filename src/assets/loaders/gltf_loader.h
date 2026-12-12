#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace vpx::assets {

enum class GltfError : uint8_t {
    FileNotFound,
    InvalidPath,
    ParseFailed,
    NoMeshesFound,
    MissingPositionAttribute
};

[[nodiscard]] std::string_view GltfErrorToString(GltfError error) noexcept;

enum class GltfAlphaMode : uint8_t {
    Opaque = 0,
    Mask   = 1,
    Blend  = 2
};

enum class GltfWrapMode : uint8_t {
    Repeat = 0,
    ClampToEdge = 1,
    MirroredRepeat = 2
};

// CPU-only intermediate vertex extracted from glTF before dual-stream baking
struct GltfVertex {
    float position[3] = { 0.0f, 0.0f, 0.0f };
    float normal[3]   = { 0.0f, 1.0f, 0.0f };
    float uv[2]       = { 0.0f, 0.0f };
    float tangent[4]  = { 1.0f, 0.0f, 0.0f, 1.0f }; // xyz = tangent, w = bitangent sign (+1/-1)
};

struct GltfSampler {
    GltfWrapMode wrapS = GltfWrapMode::Repeat;
    GltfWrapMode wrapT = GltfWrapMode::Repeat;
    bool nearestFilter = false;
};

struct GltfImageSource {
    std::string debugName;
    std::filesystem::path filePath;   // Set for external URI images (resolved relative to glTF directory)
    std::vector<uint8_t> encodedBytes; // Set for embedded GLB / data-URI images
};

struct GltfTexture {
    int32_t imageIndex = -1;   // Index into GltfModel::images (prefers KHR_texture_basisu when present)
    int32_t samplerIndex = -1; // Index into GltfModel::samplers (-1 = default repeat linear)
};

struct GltfMaterial {
    std::string name;
    glm::vec4 baseColorFactor{ 1.0f, 1.0f, 1.0f, 1.0f };
    glm::vec3 emissiveFactor{ 0.0f, 0.0f, 0.0f }; // Pre-multiplied by KHR_materials_emissive_strength
    float metallicFactor = 1.0f;
    float roughnessFactor = 1.0f;
    float normalScale = 1.0f;
    float occlusionStrength = 1.0f;
    float alphaCutoff = 0.5f;
    float ior = 1.5f;

    int32_t baseColorTexture = -1;          // Index into GltfModel::textures
    int32_t normalTexture = -1;
    int32_t metallicRoughnessTexture = -1;
    int32_t occlusionTexture = -1;
    int32_t emissiveTexture = -1;

    glm::vec2 uvOffset{ 0.0f, 0.0f };
    glm::vec2 uvScale{ 1.0f, 1.0f };
    float uvRotation = 0.0f;

    GltfAlphaMode alphaMode = GltfAlphaMode::Opaque;
    bool doubleSided = false;
    bool unlit = false;
};

struct GltfPrimitive {
    std::vector<GltfVertex> vertices;
    std::vector<uint32_t> indices;
    int32_t materialIndex = -1;
    bool hasTangents = false;
};

struct GltfMesh {
    std::string name;
    std::vector<GltfPrimitive> primitives;
};

// Scene Graph Node with accumulated World-Space Transform
struct GltfNode {
    std::string name;
    int32_t meshIndex = -1;           // Index into GltfModel::meshes (-1 if transform-only node)
    glm::mat4 localTransform{ 1.0f }; // Local TRS
    glm::mat4 worldTransform{ 1.0f }; // Parent * Local
    std::vector<int32_t> children;
};

struct GltfModel {
    std::string name;
    std::filesystem::path baseDirectory;
    std::vector<GltfMesh> meshes;
    std::vector<GltfNode> nodes;    // Flattened scene instances
    std::vector<int32_t> rootNodes; // Root node indices
    std::vector<GltfMaterial> materials;
    std::vector<GltfTexture> textures;
    std::vector<GltfSampler> samplers;
    std::vector<GltfImageSource> images;
};

class GltfLoader final {
public:
    // Load ASCII (.gltf) or Binary (.glb) via fastgltf without sequential image decoding
    [[nodiscard]] static std::expected<GltfModel, GltfError>
    LoadFromFile(const std::filesystem::path& path) noexcept;
};

} // End of namespace vpx::assets
