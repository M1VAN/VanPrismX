#include "renderer/scene/meshlet_model.h"
#include "assets/loaders/gltf_loader.h"
#include "core/logging.h"
#include "core/profiler.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace vpx::renderer {

namespace {

struct FlattenedGltfData {
    std::vector<MeshVertex> vertices;
    std::vector<uint32_t> indices;
    glm::vec3 boundingCenter{ 0.0f };
    float boundingRadius = 0.0f;
};

void AppendTransformedPrimitive(
    const assets::GltfPrimitive& prim,
    const glm::mat4& worldTransform,
    const glm::mat3& normalMat,
    FlattenedGltfData& out,
    glm::vec3& minBound,
    glm::vec3& maxBound
) noexcept {
    const auto vertexOffset = static_cast<uint32_t>(out.vertices.size());

    for (const auto& v : prim.vertices) {
        MeshVertex transformed = v;
        glm::vec3 pos3(worldTransform * glm::vec4(v.position[0], v.position[1], v.position[2], 1.0f));
        minBound = glm::min(minBound, pos3);
        maxBound = glm::max(maxBound, pos3);

        transformed.position[0] = pos3.x;
        transformed.position[1] = pos3.y;
        transformed.position[2] = pos3.z;

        glm::vec3 n = normalMat * glm::vec3(v.normal[0], v.normal[1], v.normal[2]);
        float lenSq = glm::dot(n, n);
        glm::vec3 worldNorm = (lenSq > 1e-6f) ? (n * glm::inversesqrt(lenSq)) : glm::vec3(0.0f, 1.0f, 0.0f);

        transformed.normal[0] = worldNorm.x;
        transformed.normal[1] = worldNorm.y;
        transformed.normal[2] = worldNorm.z;

        out.vertices.push_back(transformed);
    }

    for (uint32_t idx : prim.indices) {
        out.indices.push_back(vertexOffset + idx);
    }
}

FlattenedGltfData FlattenGltfPrimitives(const assets::GltfModel& model) noexcept {
    VPX_PROFILE_ZONE_COLOR("FlattenGltfPrimitive", ::vpx::profile_color::GpuMesh);

    size_t totalVertices = 0;
    size_t totalIndices = 0;
    for (const auto& node : model.nodes) {
        if (node.meshIndex < 0 || static_cast<size_t>(node.meshIndex) >= model.meshes.size()) continue;
        for (const auto& prim : model.meshes[node.meshIndex].primitives) {
            totalVertices += prim.vertices.size();
            totalIndices += prim.indices.size();
        }
    }

    FlattenedGltfData out;
    out.vertices.reserve(totalVertices);
    out.indices.reserve(totalIndices);

    glm::vec3 minBound(std::numeric_limits<float>::max());
    glm::vec3 maxBound(std::numeric_limits<float>::lowest());

    for (const auto& node : model.nodes) {
        if (node.meshIndex < 0 || static_cast<size_t>(node.meshIndex) >= model.meshes.size()) continue;
        glm::mat3 normalMat = glm::transpose(glm::inverse(glm::mat3(node.worldTransform)));

        for (const auto& prim : model.meshes[node.meshIndex].primitives) {
            AppendTransformedPrimitive(prim, node.worldTransform, normalMat, out, minBound, maxBound);
        }
    }

    if (!out.vertices.empty()) {
        out.boundingCenter = (minBound + maxBound) * 0.5f;
        out.boundingRadius = std::max(glm::length(maxBound - out.boundingCenter), 0.5f);
    }
    return out;
}

[[nodiscard]] std::expected<std::unique_ptr<rhi::Buffer>, MeshletModelError>
CreateAndUploadStorageBuffer(
    const rhi::Context& context,
    const void* ptr,
    size_t bytes,
    std::string_view name
) noexcept {
    if (bytes == 0) {
        return std::unexpected(MeshletModelError::EmptyGeometry);
    }

    auto res = rhi::Buffer::Create({
        .context = &context,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = name
    });
    if (!res) {
        VPX_LOG_ERROR(Render, "Failed to create GPU buffer '{}' : {}", name,
        rhi::BufferErrorToString(res.error()));
        return std::unexpected(MeshletModelError::BufferAllocationFailed);
    }
    res.value()->Upload(ptr, bytes);
    return std::move(res.value());
}

} // End of anonymous namespace

std::string_view MeshletModelErrorToString(MeshletModelError error) noexcept {
    switch (error) {
        case MeshletModelError::GltfLoadingFailed:      return "Failed to load glTF file";
        case MeshletModelError::EmptyGeometry:          return "Model contains no valid vertices or indices";
        case MeshletModelError::BufferAllocationFailed: return "Failed to allocate GPU meshlet buffers";
    }
    return "Unknown MeshletModel Error";
}

MeshletModel::MeshletModel(PrivateToken) noexcept {}

MeshletModel::MeshletModel(MeshletModel&& other) noexcept
    : m_context(other.m_context)
    , m_vertexBuffer(std::move(other.m_vertexBuffer))
    , m_meshletBuffer(std::move(other.m_meshletBuffer))
    , m_meshletVerticesBuffer(std::move(other.m_meshletVerticesBuffer))
    , m_meshletTrianglesBuffer(std::move(other.m_meshletTrianglesBuffer))
    , m_meshletBoundsBuffer(std::move(other.m_meshletBoundsBuffer))
    , m_totalMeshlets(other.m_totalMeshlets)
    , m_totalVertices(other.m_totalVertices)
    , m_totalTriangles(other.m_totalTriangles)
    , m_boundingCenter(other.m_boundingCenter)
    , m_boundingRadius(other.m_boundingRadius)
    , m_debugName(std::move(other.m_debugName)) {

    other.m_context = nullptr;
    other.m_totalMeshlets = 0;
    other.m_totalVertices = 0;
    other.m_totalTriangles = 0;
    other.m_boundingCenter = glm::vec3(0.0f);
    other.m_boundingRadius = 0.0f;
}

MeshletModel& MeshletModel::operator=(MeshletModel&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = other.m_context;
        m_vertexBuffer = std::move(other.m_vertexBuffer);
        m_meshletBuffer = std::move(other.m_meshletBuffer);
        m_meshletVerticesBuffer = std::move(other.m_meshletVerticesBuffer);
        m_meshletTrianglesBuffer = std::move(other.m_meshletTrianglesBuffer);
        m_meshletBoundsBuffer = std::move(other.m_meshletBoundsBuffer);
        m_totalMeshlets = other.m_totalMeshlets;
        m_totalVertices = other.m_totalVertices;
        m_totalTriangles = other.m_totalTriangles;
        m_boundingCenter = other.m_boundingCenter;
        m_boundingRadius = other.m_boundingRadius;
        m_debugName = std::move(other.m_debugName);

        other.m_context = nullptr;
        other.m_totalMeshlets = 0;
        other.m_totalVertices = 0;
        other.m_totalTriangles = 0;
        other.m_boundingCenter = glm::vec3(0.0f);
        other.m_boundingRadius = 0.0f;
    }
    return *this;
}

void MeshletModel::Destroy() noexcept {
    m_vertexBuffer.reset();
    m_meshletBuffer.reset();
    m_meshletVerticesBuffer.reset();
    m_meshletTrianglesBuffer.reset();
    m_meshletBoundsBuffer.reset();
    m_totalMeshlets = 0;
    m_totalVertices = 0;
    m_totalTriangles = 0;
    m_boundingCenter = glm::vec3(0.0f);
    m_boundingRadius = 0.0f;
    m_context = nullptr;
}

std::expected<std::unique_ptr<MeshletModel>, MeshletModelError>
MeshletModel::CreateFromData(const rhi::Context &context, const MeshletData &data, std::string_view debugName) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::CreateFromData", ::vpx::profile_color::GpuMesh);

    if (data.vertices.empty() || data.meshlets.empty()) {
        VPX_LOG_ERROR(Render, "CreateFromData failed: Empty meshlet data provided");
        return std::unexpected(MeshletModelError::EmptyGeometry);
    }

    auto model = std::make_unique<MeshletModel>(PrivateToken{});
    model->m_context = &context;
    model->m_debugName = debugName;

    auto uploadRes = model->UploadGpuBuffers(context, data);
    if (!uploadRes.has_value()) {
        return std::unexpected(uploadRes.error());
    }

    return model;
}

std::expected<std::unique_ptr<MeshletModel>, MeshletModelError>
MeshletModel::LoadFromFile(const rhi::Context &context, const std::filesystem::path &gltfPath) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::LoadFromFile", ::vpx::profile_color::GpuMesh);

    auto gltfRes = assets::GltfLoader::LoadFromFile(gltfPath);
    if (!gltfRes.has_value()) {
        VPX_LOG_ERROR(Render, "Failed to load glTF file '{}' : {}", gltfPath.string(), assets::GltfErrorToString(gltfRes.error()));
        return std::unexpected(MeshletModelError::GltfLoadingFailed);
    }

    const auto& gltfModel = gltfRes.value();
    auto flattened = FlattenGltfPrimitives(gltfModel);

    MeshletData meshletData;
    if (!flattened.vertices.empty() && !flattened.indices.empty()) {
        meshletData = MeshletBuilder::BuildMeshlets(std::move(flattened.vertices), flattened.indices);
    } else {
        VPX_LOG_WARN(Render, "glTF file '{}' had no valid primitives, falling back to procedural sphere", gltfPath.string());
        meshletData = MeshletBuilder::CreateSphereMesh(1.0f, 48, 24);
    }

    auto model = std::make_unique<MeshletModel>(PrivateToken{});
    model->m_context = &context;
    model->m_debugName = gltfPath.stem().string();
    model->m_boundingCenter = flattened.boundingCenter;
    model->m_boundingRadius = flattened.boundingRadius;

    auto uploadRes = model->UploadGpuBuffers(context, meshletData);
    if (!uploadRes.has_value()) {
        return std::unexpected(uploadRes.error());
    }


    VPX_LOG_INFO(Render, "Loaded model '{}' : {} meshlets, {} vertices (center: [{:.2f}, {:.2f}, {:.2f}], radius: {:.2f})",
        model->m_debugName,
        model->m_totalMeshlets,
        model->m_totalVertices,
        model->m_boundingCenter.x,
        model->m_boundingCenter.y,
        model->m_boundingCenter.z,
        model->m_boundingRadius);

    return model;
}

std::expected<void, MeshletModelError>
MeshletModel::UploadGpuBuffers(const rhi::Context& context, const MeshletData& data) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::UploadGpuBuffers", ::vpx::profile_color::GpuMesh);

    m_totalMeshlets = static_cast<uint32_t>(data.meshlets.size());
    m_totalVertices = static_cast<uint32_t>(data.vertices.size());
    m_totalTriangles = static_cast<uint32_t>(data.meshletTriangles.size() / 3);

    // Compute tight AABB and bounding sphere for procedural models when not already computed
    if (m_boundingRadius <= 0.0f) {
        glm::vec3 minBound(std::numeric_limits<float>::max());
        glm::vec3 maxBound(std::numeric_limits<float>::lowest());
        for (const auto& v : data.vertices) {
            glm::vec3 p(v.position[0], v.position[1], v.position[2]);
            minBound = glm::min(minBound, p);
            maxBound = glm::max(maxBound, p);
        }
        m_boundingCenter = (minBound + maxBound) * 0.5f;
        m_boundingRadius = std::max(glm::length(maxBound - m_boundingCenter), 0.5f);
    }

    if (auto res = CreateAndUploadStorageBuffer(context, data.vertices.data(), data.vertices.size() *
    sizeof(MeshVertex), "Meshlet_VertexBuffer"); res) {
        m_vertexBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    if (auto res = CreateAndUploadStorageBuffer(context, data.meshlets.data(), data.meshlets.size() *
    sizeof(Meshlet), "Meshlet_DescriptorBuffer"); res) {
        m_meshletBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    if (auto res = CreateAndUploadStorageBuffer(context, data.meshletVertices.data(),
    data.meshletVertices.size() * sizeof(uint32_t), "Meshlet_VerticesIndexBuffer"); res) {
        m_meshletVerticesBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    if (auto res = CreateAndUploadStorageBuffer(context, data.meshletTriangles.data(),
    data.meshletTriangles.size() * sizeof(uint8_t), "Meshlet_TrianglesMicroIndexBuffer"); res) {
        m_meshletTrianglesBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    if (auto res = CreateAndUploadStorageBuffer(context, data.bounds.data(), data.bounds.size() *
    sizeof(MeshletBounds), "Meshlet_BoundsBuffer"); res) {
        m_meshletBoundsBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    return {};
}

} // End of namespace vpx::renderer
