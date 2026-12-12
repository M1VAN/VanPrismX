#pragma once

#include "assets/textures/texture_loader.h"
#include "renderer/scene/gpu_material.h"
#include "renderer/scene/meshlet.h"
#include "rhi/pipeline/bindless_heap.h"
#include "rhi/resources/buffer.h"
#include "rhi/resources/image.h"
#include "rhi/vulkan/context.h"
#include "rhi/vulkan/transfer_manager.h"

#include <volk.h>
#include <glm/glm.hpp>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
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

enum class MeshletModelError : uint8_t {
    GltfLoadingFailed,
    EmptyGeometry,
    BufferAllocationFailed,
    TransferFailed
};

[[nodiscard]] std::string_view MeshletModelErrorToString(MeshletModelError error) noexcept;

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

class MeshletModel;

struct ModelUploadResult {
    std::unique_ptr<MeshletModel> model;
    rhi::TransferReceipt receipt;
    rhi::ImageTransferReceipt imageReceipt;
};

class MeshletModel final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit MeshletModel(PrivateToken) noexcept;
    ~MeshletModel() { Destroy(); }

    // Move-only RAII
    MeshletModel(const MeshletModel&) = delete;
    MeshletModel& operator=(const MeshletModel&) = delete;

    MeshletModel(MeshletModel&& other) noexcept;
    MeshletModel& operator=(MeshletModel&& other) noexcept;

    // Stages 1 & 2 (CPU-only, thread-safe): glTF parse + parallel texture decode + LPT parallel meshlet bake & alpha partition.
    [[nodiscard]] static std::expected<BakedMeshletScene, MeshletModelError>
    BakeFromFile(
        const std::filesystem::path& gltfPath,
        core::JobSystem* jobSystem = nullptr,
        bool allowBlockCompression = true
    ) noexcept;

    // Stage 3 (DeviceLocal VMA alloc + chunked DMA upload via TransferManager; call on Pinned I/O Thread or startup).
    [[nodiscard]] static std::expected<ModelUploadResult, MeshletModelError>
    CreateFromBakedScene(
        const rhi::Context& context,
        rhi::TransferManager& transferManager,
        rhi::BindlessHeap* bindlessHeap,
        const BakedMeshletScene& baked
    ) noexcept;

    // Synchronous convenience wrapper (Stages 1-3 + WaitUntilComplete; caller still records QFOT acquire on first frame).
    [[nodiscard]] static std::expected<ModelUploadResult, MeshletModelError>
    LoadFromFile(
        const rhi::Context& context,
        rhi::TransferManager& transferManager,
        rhi::BindlessHeap* bindlessHeap,
        const std::filesystem::path& gltfPath,
        core::JobSystem* jobSystem = nullptr
    ) noexcept;

    [[nodiscard]] static std::expected<ModelUploadResult, MeshletModelError>
    CreateFromData(
        const rhi::Context& context,
        rhi::TransferManager& transferManager,
        const MeshletData& data,
        std::string_view debugName = "ProceduralModel"
    ) noexcept;

    void Destroy() noexcept;

    // Releases bindless handles into BindlessHeap deferred garbage queue (call before destroying a swapped-out model)
    void RetireTextures(rhi::BindlessHeap& bindlessHeap, uint64_t retirementTimeline) noexcept;

    // 64-bit BDA
    [[nodiscard]] VkDeviceAddress GetVertexPositionBufferAddress() const noexcept {
        return m_vertexPositionBuffer ? m_vertexPositionBuffer->GetDeviceAddress() : 0;
    }
    [[nodiscard]] VkDeviceAddress GetVertexAttributeBufferAddress() const noexcept {
        return m_vertexAttributeBuffer ? m_vertexAttributeBuffer->GetDeviceAddress() : 0;
    }
    [[nodiscard]] VkDeviceAddress GetMeshletBufferAddress() const noexcept {
        return m_meshletBuffer ? m_meshletBuffer->GetDeviceAddress() : 0;
    }
    [[nodiscard]] VkDeviceAddress GetMeshletVerticesAddress() const noexcept {
        return m_meshletVerticesBuffer ? m_meshletVerticesBuffer->GetDeviceAddress() : 0;
    }
    [[nodiscard]] VkDeviceAddress GetMeshletTrianglesAddress() const noexcept {
        return m_meshletTrianglesBuffer ? m_meshletTrianglesBuffer->GetDeviceAddress() : 0;
    }
    [[nodiscard]] VkDeviceAddress GetMeshletBoundsAddress() const noexcept {
        return m_meshletBoundsBuffer ? m_meshletBoundsBuffer->GetDeviceAddress() : 0;
    }
    [[nodiscard]] VkDeviceAddress GetMaterialBufferAddress() const noexcept {
        return m_materialBuffer ? m_materialBuffer->GetDeviceAddress() : 0;
    }

    // Geometry & Partition Counts
    [[nodiscard]] uint32_t GetTotalMeshlets() const noexcept { return m_totalMeshlets; }
    [[nodiscard]] uint32_t GetOpaqueMeshletCount() const noexcept { return m_opaqueMeshletCount; }
    [[nodiscard]] uint32_t GetMaskMeshletCount() const noexcept { return m_maskMeshletCount; }
    [[nodiscard]] uint32_t GetTotalVertices() const noexcept { return m_totalVertices; }
    [[nodiscard]] uint32_t GetTotalTriangles() const noexcept { return m_totalTriangles; }
    [[nodiscard]] uint32_t GetMaterialCount() const noexcept { return m_materialCount; }

    // Bounding Sphere & Automatic Camera Framing
    [[nodiscard]] const glm::vec3& GetBoundingCenter() const noexcept { return m_boundingCenter; }
    [[nodiscard]] float GetBoundingRadius() const noexcept { return m_boundingRadius; }
    [[nodiscard]] glm::vec3 GetInitialCameraPosition() const noexcept {
        return m_boundingCenter + glm::vec3(0.0f, m_boundingRadius * 0.4f, m_boundingRadius * 2.2f);
    }
    [[nodiscard]] std::string_view GetDebugName() const noexcept { return m_debugName; }

private:
    struct OwnedTexture {
        std::unique_ptr<rhi::Image> image;
        rhi::TextureHandle handle{};
    };

    static void BakeMaterialsAndTextures(
        const assets::GltfModel& gltfModel,
        core::JobSystem* jobSystem,
        bool allowBlockCompression,
        BakedMeshletScene& outScene
    ) noexcept;

    [[nodiscard]] std::expected<rhi::ImageTransferReceipt, MeshletModelError> UploadAndRegisterTextures(
        const rhi::Context& context,
        rhi::TransferManager& transferManager,
        rhi::BindlessHeap* bindlessHeap,
        const BakedMeshletScene& baked,
        std::vector<GpuMaterial>& resolvedMaterials
    ) noexcept;

    [[nodiscard]] std::expected<rhi::TransferReceipt, MeshletModelError> UploadGpuBuffers(
        const rhi::Context& context,
        rhi::TransferManager& transferManager,
        const MeshletData& data,
        std::span<const GpuMaterial> materials
    ) noexcept;

    const rhi::Context* m_context = nullptr;

    std::unique_ptr<rhi::Buffer> m_vertexPositionBuffer;
    std::unique_ptr<rhi::Buffer> m_vertexAttributeBuffer;
    std::unique_ptr<rhi::Buffer> m_meshletBuffer;
    std::unique_ptr<rhi::Buffer> m_meshletVerticesBuffer;
    std::unique_ptr<rhi::Buffer> m_meshletTrianglesBuffer;
    std::unique_ptr<rhi::Buffer> m_meshletBoundsBuffer;
    std::unique_ptr<rhi::Buffer> m_materialBuffer;

    std::vector<OwnedTexture> m_textures;

    uint32_t m_totalMeshlets = 0;
    uint32_t m_opaqueMeshletCount = 0;
    uint32_t m_maskMeshletCount = 0;
    uint32_t m_totalVertices = 0;
    uint32_t m_totalTriangles = 0;
    uint32_t m_materialCount = 0;

    glm::vec3 m_boundingCenter{ 0.0f };
    float m_boundingRadius = 0.0f;

    std::string m_debugName;
};

} // End of namespace vpx::renderer
