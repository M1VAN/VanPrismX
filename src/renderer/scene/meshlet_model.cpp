#include "renderer/scene/meshlet_model.h"

#include "core/logging.h"
#include "core/profiler.h"

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

namespace vpx::renderer {

namespace {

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
    : m_context(std::exchange(other.m_context, nullptr))
    , m_vertexPositionBuffer(std::move(other.m_vertexPositionBuffer))
    , m_vertexAttributeBuffer(std::move(other.m_vertexAttributeBuffer))
    , m_meshletBuffer(std::move(other.m_meshletBuffer))
    , m_meshletVerticesBuffer(std::move(other.m_meshletVerticesBuffer))
    , m_meshletTrianglesBuffer(std::move(other.m_meshletTrianglesBuffer))
    , m_meshletBoundsBuffer(std::move(other.m_meshletBoundsBuffer))
    , m_materialBuffer(std::move(other.m_materialBuffer))
    , m_textures(std::move(other.m_textures))
    , m_totalMeshlets(std::exchange(other.m_totalMeshlets, 0u))
    , m_opaqueMeshletCount(std::exchange(other.m_opaqueMeshletCount, 0u))
    , m_maskMeshletCount(std::exchange(other.m_maskMeshletCount, 0u))
    , m_totalVertices(std::exchange(other.m_totalVertices, 0u))
    , m_totalTriangles(std::exchange(other.m_totalTriangles, 0u))
    , m_materialCount(std::exchange(other.m_materialCount, 0u))
    , m_boundingCenter(std::exchange(other.m_boundingCenter, glm::vec3(0.0f)))
    , m_boundingRadius(std::exchange(other.m_boundingRadius, 0.0f))
    , m_debugName(std::move(other.m_debugName)) {}

MeshletModel& MeshletModel::operator=(MeshletModel&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = std::exchange(other.m_context, nullptr);
        m_vertexPositionBuffer = std::move(other.m_vertexPositionBuffer);
        m_vertexAttributeBuffer = std::move(other.m_vertexAttributeBuffer);
        m_meshletBuffer = std::move(other.m_meshletBuffer);
        m_meshletVerticesBuffer = std::move(other.m_meshletVerticesBuffer);
        m_meshletTrianglesBuffer = std::move(other.m_meshletTrianglesBuffer);
        m_meshletBoundsBuffer = std::move(other.m_meshletBoundsBuffer);
        m_materialBuffer = std::move(other.m_materialBuffer);
        m_textures = std::move(other.m_textures);
        m_totalMeshlets = std::exchange(other.m_totalMeshlets, 0u);
        m_opaqueMeshletCount = std::exchange(other.m_opaqueMeshletCount, 0u);
        m_maskMeshletCount = std::exchange(other.m_maskMeshletCount, 0u);
        m_totalVertices = std::exchange(other.m_totalVertices, 0u);
        m_totalTriangles = std::exchange(other.m_totalTriangles, 0u);
        m_materialCount = std::exchange(other.m_materialCount, 0u);
        m_boundingCenter = std::exchange(other.m_boundingCenter, glm::vec3(0.0f));
        m_boundingRadius = std::exchange(other.m_boundingRadius, 0.0f);
        m_debugName = std::move(other.m_debugName);
    }
    return *this;
}

void MeshletModel::Destroy() noexcept {
    m_textures.clear();
    m_materialBuffer.reset();
    m_vertexPositionBuffer.reset();
    m_vertexAttributeBuffer.reset();
    m_meshletBuffer.reset();
    m_meshletVerticesBuffer.reset();
    m_meshletTrianglesBuffer.reset();
    m_meshletBoundsBuffer.reset();
    m_totalMeshlets = 0;
    m_opaqueMeshletCount = 0;
    m_maskMeshletCount = 0;
    m_totalVertices = 0;
    m_totalTriangles = 0;
    m_materialCount = 0;
    m_boundingCenter = glm::vec3(0.0f);
    m_boundingRadius = 0.0f;
    m_context = nullptr;
}

std::expected<BakedMeshletScene, MeshletModelError>
MeshletModel::BakeFromFile(
    const std::filesystem::path& gltfPath,
    core::JobSystem* jobSystem,
    bool allowBlockCompression
) noexcept {
    auto res = MeshletSceneBaker::BakeFromFile(gltfPath, jobSystem, allowBlockCompression);
    if (!res.has_value()) {
        return std::unexpected(
            res.error() == MeshletBakeError::GltfLoadingFailed
                ? MeshletModelError::GltfLoadingFailed
                : MeshletModelError::EmptyGeometry
        );
    }
    return std::move(res.value());
}

std::expected<ModelUploadResult, MeshletModelError>
MeshletModel::CreateFromBakedScene(
    const rhi::Context& context,
    rhi::TransferManager& transferManager,
    rhi::BindlessHeap* bindlessHeap,
    const BakedMeshletScene& baked
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::CreateFromBakedScene", ::vpx::profile_color::GpuMesh);

    if (baked.meshletData.positions.empty() || baked.meshletData.meshlets.empty()) {
        VPX_LOG_ERROR(Render, "CreateFromBakedScene failed: Empty meshlet data");
        return std::unexpected(MeshletModelError::EmptyGeometry);
    }

    auto model = std::make_unique<MeshletModel>(PrivateToken{});
    model->m_context = &context;
    model->m_debugName = baked.debugName;
    model->m_boundingCenter = baked.boundingCenter;
    model->m_boundingRadius = baked.boundingRadius;
    model->m_opaqueMeshletCount = baked.opaqueMeshletCount;
    model->m_maskMeshletCount = baked.maskMeshletCount;

    std::vector<GpuMaterial> resolvedMaterials = baked.materials;
    if (resolvedMaterials.empty()) {
        resolvedMaterials.push_back(GpuMaterial{});
    }

    auto imgReceiptRes = model->UploadAndRegisterTextures(
        context, transferManager, bindlessHeap, baked, resolvedMaterials
    );
    if (!imgReceiptRes.has_value()) {
        return std::unexpected(imgReceiptRes.error());
    }
    rhi::ImageTransferReceipt imgReceipt = std::move(imgReceiptRes.value());

    auto receiptRes = model->UploadGpuBuffers(context, transferManager, baked.meshletData, resolvedMaterials);
    if (!receiptRes.has_value()) {
        if (imgReceipt.timelineValue > 0) {
            transferManager.WaitUntilComplete(imgReceipt.timelineValue);
        }
        if (bindlessHeap != nullptr) {
            model->RetireTextures(*bindlessHeap, 0);
        }
        return std::unexpected(receiptRes.error());
    }

    VPX_LOG_INFO(Render, "Uploaded model '{}': {} meshlets ({} opaque, {} mask), {} vertices, {} materials, {} GPU textures",
                 model->m_debugName,
                 model->m_totalMeshlets,
                 model->m_opaqueMeshletCount,
                 model->m_maskMeshletCount,
                 model->m_totalVertices,
                 model->m_materialCount,
                 model->m_textures.size());

    return ModelUploadResult{
        .model = std::move(model),
        .receipt = std::move(receiptRes.value()),
        .imageReceipt = std::move(imgReceipt)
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

    if (data.positions.empty() || data.meshlets.empty()) {
        VPX_LOG_ERROR(Render, "CreateFromData failed: Empty meshlet data provided");
        return std::unexpected(MeshletModelError::EmptyGeometry);
    }

    auto model = std::make_unique<MeshletModel>(PrivateToken{});
    model->m_context = &context;
    model->m_debugName = debugName;
    model->m_opaqueMeshletCount = static_cast<uint32_t>(data.meshlets.size());
    model->m_maskMeshletCount = 0;

    const std::array<GpuMaterial, 1> defaultMat = { GpuMaterial{} };
    auto receiptRes = model->UploadGpuBuffers(context, transferManager, data, defaultMat);
    if (!receiptRes.has_value()) {
        return std::unexpected(receiptRes.error());
    }

    return ModelUploadResult{
        .model = std::move(model),
        .receipt = std::move(receiptRes.value()),
        .imageReceipt = {}
    };
}

std::expected<ModelUploadResult, MeshletModelError>
MeshletModel::LoadFromFile(
    const rhi::Context& context,
    rhi::TransferManager& transferManager,
    rhi::BindlessHeap* bindlessHeap,
    const std::filesystem::path& gltfPath,
    core::JobSystem* jobSystem
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::LoadFromFile", ::vpx::profile_color::GpuMesh);

    auto bakedRes = BakeFromFile(gltfPath, jobSystem, context.GetGpuInfo().textureCompressionBC);
    if (!bakedRes.has_value()) {
        return std::unexpected(bakedRes.error());
    }

    auto uploadRes = CreateFromBakedScene(context, transferManager, bindlessHeap, bakedRes.value());
    if (!uploadRes.has_value()) {
        return std::unexpected(uploadRes.error());
    }

    const uint64_t waitTimeline = std::max(
        uploadRes->receipt.timelineValue,
        uploadRes->imageReceipt.timelineValue
    );
    if (waitTimeline > 0) {
        transferManager.WaitUntilComplete(waitTimeline);
    }
    return uploadRes;
}

std::expected<rhi::TransferReceipt, MeshletModelError>
MeshletModel::UploadGpuBuffers(
    const rhi::Context& context,
    rhi::TransferManager& transferManager,
    const MeshletData& data,
    std::span<const GpuMaterial> materials
) noexcept {
    VPX_PROFILE_ZONE_COLOR("MeshletModel::UploadGpuBuffers", ::vpx::profile_color::GpuMesh);

    m_totalMeshlets = static_cast<uint32_t>(data.meshlets.size());
    m_totalVertices = static_cast<uint32_t>(data.positions.size());
    m_materialCount = static_cast<uint32_t>(materials.size());
    uint32_t totalTriangles = 0;
    for (const auto& meshlet : data.meshlets) {
        totalTriangles += meshlet.GetTriangleCount();
    }
    m_totalTriangles = totalTriangles;

    if (m_boundingRadius <= 0.0f) {
        glm::vec3 minBound(std::numeric_limits<float>::max());
        glm::vec3 maxBound(std::numeric_limits<float>::lowest());
        for (const auto& v : data.positions) {
            glm::vec3 p(v.position[0], v.position[1], v.position[2]);
            minBound = glm::min(minBound, p);
            maxBound = glm::max(maxBound, p);
        }
        m_boundingCenter = (minBound + maxBound) * 0.5f;
        m_boundingRadius = std::max(glm::length(maxBound - m_boundingCenter), 0.5f);
    }

    const size_t posBytes = data.positions.size() * sizeof(VertexPosition);
    const size_t attrBytes = data.attributes.size() * sizeof(VertexAttribute);
    const size_t meshletBytes = data.meshlets.size() * sizeof(Meshlet);
    const size_t meshletVertexBytes = data.meshletVertices.size() * sizeof(uint32_t);
    const size_t meshletTriangleBytes = data.meshletTriangles.size() * sizeof(uint8_t);
    const size_t boundsBytes = data.bounds.size() * sizeof(MeshletBounds);
    const size_t materialBytes = materials.size() * sizeof(GpuMaterial);

    if (auto res = CreateDeviceStorageBuffer(context, posBytes, "Meshlet_VertexPositionBuffer"); res) {
        m_vertexPositionBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    if (auto res = CreateDeviceStorageBuffer(context, attrBytes, "Meshlet_VertexAttributeBuffer"); res) {
        m_vertexAttributeBuffer = std::move(*res);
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

    if (auto res = CreateDeviceStorageBuffer(context, materialBytes, "Meshlet_MaterialBuffer"); res) {
        m_materialBuffer = std::move(*res);
    } else return std::unexpected(res.error());

    const std::array<rhi::BufferUploadDesc, 7> uploads = {{
        { m_vertexPositionBuffer->GetHandle(),   data.positions.data(),        posBytes,             0 },
        { m_vertexAttributeBuffer->GetHandle(),  data.attributes.data(),       attrBytes,            0 },
        { m_meshletBuffer->GetHandle(),          data.meshlets.data(),         meshletBytes,         0 },
        { m_meshletVerticesBuffer->GetHandle(),  data.meshletVertices.data(),  meshletVertexBytes,   0 },
        { m_meshletTrianglesBuffer->GetHandle(), data.meshletTriangles.data(), meshletTriangleBytes, 0 },
        { m_meshletBoundsBuffer->GetHandle(),    data.bounds.data(),           boundsBytes,          0 },
        { m_materialBuffer->GetHandle(),         materials.data(),             materialBytes,        0 }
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
