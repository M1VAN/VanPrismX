#include "renderer/scene/meshlet_model.h"

#include "assets/loaders/gltf_loader.h"
#include "core/assert.h"
#include "core/logging.h"
#include "core/profiler.h"
#include "core/threading/job_system.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <ranges>
#include <utility>
#include <vector>

namespace vpx::renderer {

namespace {

struct PrimitiveJob {
    const assets::GltfPrimitive* prim = nullptr;
    glm::mat4 worldTransform{ 1.0f };
    glm::mat3 normalMat{ 1.0f };
};

struct PrimitiveBakeResult {
    MeshletData data;
    glm::vec3 minBound{ std::numeric_limits<float>::max() };
    glm::vec3 maxBound{ std::numeric_limits<float>::lowest() };
};

struct PrimOffsets {
    uint32_t vertexBase = 0;
    uint32_t meshletBase = 0;
    uint32_t meshletVertexBase = 0;
    uint32_t meshletTriangleBase = 0;
};

PrimitiveBakeResult BakeSinglePrimitive(
    const PrimitiveJob& job,
    core::JobSystem* singlePrimJobSystem
) noexcept {
    PrimitiveBakeResult out;
    std::vector<MeshVertex> localVerts;
    localVerts.reserve(job.prim->vertices.size());

    for (const auto& v : job.prim->vertices) {
        MeshVertex transformed = v;
        glm::vec3 pos3(job.worldTransform * glm::vec4(v.position[0], v.position[1], v.position[2], 1.0f));
        out.minBound = glm::min(out.minBound, pos3);
        out.maxBound = glm::max(out.maxBound, pos3);

        transformed.position[0] = pos3.x;
        transformed.position[1] = pos3.y;
        transformed.position[2] = pos3.z;

        glm::vec3 n = job.normalMat * glm::vec3(v.normal[0], v.normal[1], v.normal[2]);
        float lenSq = glm::dot(n, n);
        glm::vec3 worldNorm = (lenSq > 1e-6f) ? (n * glm::inversesqrt(lenSq)) : glm::vec3(0.0f, 1.0f, 0.0f);

        transformed.normal[0] = worldNorm.x;
        transformed.normal[1] = worldNorm.y;
        transformed.normal[2] = worldNorm.z;

        localVerts.push_back(transformed);
    }

    out.data = MeshletBuilder::BuildMeshlets(
        std::move(localVerts),
        job.prim->indices,
        k_MaxMeshletVertices,
        k_MaxMeshletTriangles,
        0.5f,
        singlePrimJobSystem,
        false
    );
    return out;
}

[[nodiscard]] std::expected<std::unique_ptr<rhi::Buffer>, MeshletModelError>
CreateDeviceStorageBuffer(
    const rhi::Context& context,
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
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = name
    });
    if (!res.has_value()) {
        VPX_LOG_ERROR(Render, "Failed to create DeviceLocal GPU buffer '{}': {}",
                      name, rhi::BufferErrorToString(res.error()));
        return std::unexpected(MeshletModelError::BufferAllocationFailed);
    }
    return std::move(res.value());
}

} // namespace

std::string_view MeshletModelErrorToString(MeshletModelError error) noexcept {
    switch (error) {
        case MeshletModelError::GltfLoadingFailed:      return "Failed to load glTF file";
        case MeshletModelError::EmptyGeometry:          return "Model contains no valid vertices or indices";
        case MeshletModelError::BufferAllocationFailed: return "Failed to allocate GPU meshlet buffers";
        case MeshletModelError::TransferFailed:         return "Failed to upload meshlet buffers via TransferManager";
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

std::expected<BakedMeshletScene, MeshletModelError>
MeshletModel::BakeFromFile(const std::filesystem::path& gltfPath, core::JobSystem* jobSystem) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::BakeFromFile", ::vpx::profile_color::GpuMesh);

    auto gltfRes = assets::GltfLoader::LoadFromFile(gltfPath);
    if (!gltfRes.has_value()) {
        VPX_LOG_ERROR(Render, "Failed to load glTF file '{}': {}",
                      gltfPath.string(), assets::GltfErrorToString(gltfRes.error()));
        return std::unexpected(MeshletModelError::GltfLoadingFailed);
    }

    const auto& gltfModel = gltfRes.value();

    std::vector<PrimitiveJob> primJobs;
    for (const auto& node : gltfModel.nodes) {
        if (node.meshIndex < 0 || static_cast<size_t>(node.meshIndex) >= gltfModel.meshes.size()) {
            continue;
        }
        const glm::mat3 normalMat = glm::transpose(glm::inverse(glm::mat3(node.worldTransform)));
        for (const auto& prim : gltfModel.meshes[node.meshIndex].primitives) {
            if (!prim.vertices.empty() && !prim.indices.empty()) {
                primJobs.push_back(PrimitiveJob{
                    .prim = &prim,
                    .worldTransform = node.worldTransform,
                    .normalMat = normalMat
                });
            }
        }
    }

    BakedMeshletScene scene;
    scene.debugName = gltfPath.stem().string();

    if (primJobs.empty()) {
        VPX_LOG_WARN(Render, "glTF file '{}' had no valid primitives, falling back to procedural sphere",
                     gltfPath.string());
        scene.meshletData = MeshletBuilder::CreateSphereMesh(1.0f, 48, 24);
        scene.boundingCenter = glm::vec3(0.0f);
        scene.boundingRadius = 1.0f;
        return scene;
    }

    // LPT schedule: heaviest primitives start first so workers never stall on a long tail
    std::ranges::sort(primJobs, [](const PrimitiveJob& a, const PrimitiveJob& b) {
        return a.prim->indices.size() > b.prim->indices.size();
    });

    const size_t primCount = primJobs.size();
    std::vector<PrimitiveBakeResult> results(primCount);

    if (jobSystem != nullptr && primCount > 1) {
        jobSystem->ParallelFor(
            static_cast<uint32_t>(primCount),
            1u,
            [&](uint32_t start, uint32_t end, uint32_t) noexcept {
                for (uint32_t i = start; i < end; ++i) {
                    results[i] = BakeSinglePrimitive(primJobs[i], nullptr);
                }
            }
        );
    } else {
        core::JobSystem* singlePrimJs = (primCount == 1) ? jobSystem : nullptr;
        for (size_t i = 0; i < primCount; ++i) {
            results[i] = BakeSinglePrimitive(primJobs[i], singlePrimJs);
        }
    }

    // Single-threaded prefix-sum for exact final offsets
    std::vector<PrimOffsets> offsets(primCount);
    uint32_t totalVertices = 0;
    uint32_t totalMeshlets = 0;
    uint32_t totalMeshletVertices = 0;
    uint32_t totalMeshletTriangles = 0;

    glm::vec3 globalMin(std::numeric_limits<float>::max());
    glm::vec3 globalMax(std::numeric_limits<float>::lowest());

    for (size_t i = 0; i < primCount; ++i) {
        const auto& r = results[i];
        offsets[i] = PrimOffsets{
            .vertexBase = totalVertices,
            .meshletBase = totalMeshlets,
            .meshletVertexBase = totalMeshletVertices,
            .meshletTriangleBase = totalMeshletTriangles
        };

        if (r.data.meshlets.empty()) {
            continue;
        }

        VPX_ASSERT((r.data.meshletTriangles.size() % 4u) == 0u,
                   "Primitive meshletTriangles byte size must be 4-byte aligned");

        totalVertices += static_cast<uint32_t>(r.data.vertices.size());
        totalMeshlets += static_cast<uint32_t>(r.data.meshlets.size());
        totalMeshletVertices += static_cast<uint32_t>(r.data.meshletVertices.size());
        totalMeshletTriangles += static_cast<uint32_t>(r.data.meshletTriangles.size());

        globalMin = glm::min(globalMin, r.minBound);
        globalMax = glm::max(globalMax, r.maxBound);
    }

    if (totalMeshlets == 0) {
        VPX_LOG_ERROR(Render, "BakeFromFile produced 0 meshlets for '{}'", gltfPath.string());
        return std::unexpected(MeshletModelError::EmptyGeometry);
    }

    scene.meshletData.vertices.resize(totalVertices);
    scene.meshletData.meshlets.resize(totalMeshlets);
    scene.meshletData.bounds.resize(totalMeshlets);
    scene.meshletData.meshletVertices.resize(totalMeshletVertices);
    scene.meshletData.meshletTriangles.resize(totalMeshletTriangles);

    auto stitchPrimitive = [&](size_t i) noexcept {
        const auto& r = results[i];
        if (r.data.meshlets.empty()) {
            return;
        }
        const PrimOffsets& off = offsets[i];

        std::memcpy(
            scene.meshletData.vertices.data() + off.vertexBase,
            r.data.vertices.data(),
            r.data.vertices.size() * sizeof(MeshVertex)
        );
        std::memcpy(
            scene.meshletData.bounds.data() + off.meshletBase,
            r.data.bounds.data(),
            r.data.bounds.size() * sizeof(MeshletBounds)
        );
        std::memcpy(
            scene.meshletData.meshletTriangles.data() + off.meshletTriangleBase,
            r.data.meshletTriangles.data(),
            r.data.meshletTriangles.size() * sizeof(uint8_t)
        );

        for (size_t j = 0; j < r.data.meshletVertices.size(); ++j) {
            scene.meshletData.meshletVertices[off.meshletVertexBase + j] =
                off.vertexBase + r.data.meshletVertices[j];
        }

        for (size_t m = 0; m < r.data.meshlets.size(); ++m) {
            const Meshlet& src = r.data.meshlets[m];
            scene.meshletData.meshlets[off.meshletBase + m] = Meshlet{
                .vertexOffset = off.meshletVertexBase + src.vertexOffset,
                .triangleOffset = off.meshletTriangleBase + src.triangleOffset,
                .vertexCount = src.vertexCount,
                .triangleCount = src.triangleCount
            };
        }
    };

    if (jobSystem != nullptr && primCount >= 32) {
        jobSystem->ParallelFor(
            static_cast<uint32_t>(primCount),
            16u,
            [&](uint32_t start, uint32_t end, uint32_t) noexcept {
                for (uint32_t i = start; i < end; ++i) {
                    stitchPrimitive(i);
                }
            }
        );
    } else {
        for (size_t i = 0; i < primCount; ++i) {
            stitchPrimitive(i);
        }
    }

    scene.boundingCenter = (globalMin + globalMax) * 0.5f;
    scene.boundingRadius = std::max(glm::length(globalMax - scene.boundingCenter), 0.5f);

    VPX_LOG_INFO(Render, "Baked '{}': {} primitives -> {} meshlets, {} vertices",
                 scene.debugName, primCount, totalMeshlets, totalVertices);
    return scene;
}

std::expected<ModelUploadResult, MeshletModelError>
MeshletModel::CreateFromBakedScene(
    const rhi::Context& context,
    rhi::TransferManager& transferManager,
    const BakedMeshletScene& baked
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::CreateFromBakedScene", ::vpx::profile_color::GpuMesh);

    if (baked.meshletData.vertices.empty() || baked.meshletData.meshlets.empty()) {
        VPX_LOG_ERROR(Render, "CreateFromBakedScene failed: Empty meshlet data");
        return std::unexpected(MeshletModelError::EmptyGeometry);
    }

    auto model = std::make_unique<MeshletModel>(PrivateToken{});
    model->m_context = &context;
    model->m_debugName = baked.debugName;
    model->m_boundingCenter = baked.boundingCenter;
    model->m_boundingRadius = baked.boundingRadius;

    auto receiptRes = model->UploadGpuBuffers(context, transferManager, baked.meshletData);
    if (!receiptRes.has_value()) {
        return std::unexpected(receiptRes.error());
    }

    VPX_LOG_INFO(Render, "Uploaded model '{}': {} meshlets, {} vertices (center: [{:.2f}, {:.2f}, {:.2f}], radius: {:.2f})",
                 model->m_debugName,
                 model->m_totalMeshlets,
                 model->m_totalVertices,
                 model->m_boundingCenter.x,
                 model->m_boundingCenter.y,
                 model->m_boundingCenter.z,
                 model->m_boundingRadius);

    return ModelUploadResult{
        .model = std::move(model),
        .receipt = std::move(receiptRes.value())
    };
}

std::expected<ModelUploadResult, MeshletModelError>
MeshletModel::CreateFromData(
    const rhi::Context& context,
    rhi::TransferManager& transferManager,
    const MeshletData& data,
    std::string_view debugName
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::CreateFromData", ::vpx::profile_color::GpuMesh);

    if (data.vertices.empty() || data.meshlets.empty()) {
        VPX_LOG_ERROR(Render, "CreateFromData failed: Empty meshlet data provided");
        return std::unexpected(MeshletModelError::EmptyGeometry);
    }

    auto model = std::make_unique<MeshletModel>(PrivateToken{});
    model->m_context = &context;
    model->m_debugName = debugName;

    auto receiptRes = model->UploadGpuBuffers(context, transferManager, data);
    if (!receiptRes.has_value()) {
        return std::unexpected(receiptRes.error());
    }

    return ModelUploadResult{
        .model = std::move(model),
        .receipt = std::move(receiptRes.value())
    };
}

std::expected<ModelUploadResult, MeshletModelError>
MeshletModel::LoadFromFile(
    const rhi::Context& context,
    rhi::TransferManager& transferManager,
    const std::filesystem::path& gltfPath,
    core::JobSystem* jobSystem
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::LoadFromFile", ::vpx::profile_color::GpuMesh);

    auto bakedRes = BakeFromFile(gltfPath, jobSystem);
    if (!bakedRes.has_value()) {
        return std::unexpected(bakedRes.error());
    }

    auto uploadRes = CreateFromBakedScene(context, transferManager, bakedRes.value());
    if (!uploadRes.has_value()) {
        return std::unexpected(uploadRes.error());
    }

    transferManager.WaitUntilComplete(uploadRes->receipt.timelineValue);
    return uploadRes;
}

std::expected<rhi::TransferReceipt, MeshletModelError>
MeshletModel::UploadGpuBuffers(
    const rhi::Context& context,
    rhi::TransferManager& transferManager,
    const MeshletData& data
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::UploadGpuBuffers", ::vpx::profile_color::GpuMesh);

    m_totalMeshlets = static_cast<uint32_t>(data.meshlets.size());
    m_totalVertices = static_cast<uint32_t>(data.vertices.size());
    uint32_t totalTriangles = 0;
    for (const auto& meshlet : data.meshlets) {
        totalTriangles += meshlet.triangleCount;
    }
    m_totalTriangles = totalTriangles;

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

    const size_t vertexBytes = data.vertices.size() * sizeof(MeshVertex);
    const size_t meshletBytes = data.meshlets.size() * sizeof(Meshlet);
    const size_t meshletVertexBytes = data.meshletVertices.size() * sizeof(uint32_t);
    const size_t meshletTriangleBytes = data.meshletTriangles.size() * sizeof(uint8_t);
    const size_t boundsBytes = data.bounds.size() * sizeof(MeshletBounds);

    if (auto res = CreateDeviceStorageBuffer(context, vertexBytes, "Meshlet_VertexBuffer"); res) {
        m_vertexBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    if (auto res = CreateDeviceStorageBuffer(context, meshletBytes, "Meshlet_DescriptorBuffer"); res) {
        m_meshletBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    if (auto res = CreateDeviceStorageBuffer(context, meshletVertexBytes, "Meshlet_VerticesIndexBuffer"); res) {
        m_meshletVerticesBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    if (auto res = CreateDeviceStorageBuffer(context, meshletTriangleBytes, "Meshlet_TrianglesMicroIndexBuffer"); res) {
        m_meshletTrianglesBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    if (auto res = CreateDeviceStorageBuffer(context, boundsBytes, "Meshlet_BoundsBuffer"); res) {
        m_meshletBoundsBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    const std::array<rhi::BufferUploadDesc, 5> uploads = {{
        { m_vertexBuffer->GetHandle(),           data.vertices.data(),         vertexBytes,          0 },
        { m_meshletBuffer->GetHandle(),          data.meshlets.data(),         meshletBytes,         0 },
        { m_meshletVerticesBuffer->GetHandle(),  data.meshletVertices.data(),  meshletVertexBytes,   0 },
        { m_meshletTrianglesBuffer->GetHandle(), data.meshletTriangles.data(), meshletTriangleBytes, 0 },
        { m_meshletBoundsBuffer->GetHandle(),    data.bounds.data(),           boundsBytes,          0 }
    }};

    auto transferRes = transferManager.UploadBuffers(uploads);
    if (!transferRes.has_value()) {
        VPX_LOG_ERROR(Render, "TransferManager::UploadBuffers failed for '{}': {}",
                      m_debugName, rhi::TransferErrorToString(transferRes.error()));
        return std::unexpected(MeshletModelError::TransferFailed);
    }

    return std::move(transferRes.value());
}

} // End of namespace vpx::renderer
