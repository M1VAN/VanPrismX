#pragma once

#include "core/geometry.h"

#include <glm/glm.hpp>
#include <expected>
#include <filesystem>
#include <string>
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

struct GltfPrimitive {
    std::vector<MeshVertex> vertices;
    std::vector<uint32_t> indices;
    int32_t materialIndex = -1;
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
    glm::mat4 worldTransform{ 1.0f }; // Parent * Local (Ready for GPU Instance Buffer / Push Constants)
    std::vector<int32_t> children;
};

struct GltfModel {
    std::string name;
    std::vector<GltfMesh> meshes;
    std::vector<GltfNode> nodes;    // Flattened scene instances
    std::vector<int32_t> rootNodes; // Root node indices

    // Model Bounding Volume
    float boundingSphereCenter[3] = { 0.0f, 0.0f, 0.0f };
    float boundingSphereRadius = 1.0f;
};

class GltfLoader final {
public:
    // Load ASCII (.gltf) or Binary (.glb) via fastgltf
    [[nodiscard]] static std::expected<GltfModel, GltfError>
    LoadFromFile(const std::filesystem::path& path) noexcept;
};

} // End of namespace vpx::assets
