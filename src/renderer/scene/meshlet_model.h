#pragma once

#include "renderer/scene/meshlet.h"
#include "rhi/resources/buffer.h"
#include "rhi/vulkan/context.h"

#include <volk.h>
#include <glm/glm.hpp>

#include <expected>
#include <filesystem>
#include <memory>
#include <string_view>
#include <cstdint>

namespace vpx::renderer {

enum class MeshletModelError : uint8_t {
    GltfLoadingFailed,
    EmptyGeometry,
    BufferAllocationFailed
};

[[nodiscard]] std::string_view MeshletModelErrorToString(MeshletModelError error) noexcept;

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

    // Factory methods
    [[nodiscard]] static std::expected<std::unique_ptr<MeshletModel>, MeshletModelError>
    LoadFromFile(const rhi::Context& context, const std::filesystem::path& gltfPath) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<MeshletModel>, MeshletModelError>
    CreateFromData(const rhi::Context& context, const MeshletData& data, std::string_view debugName = "ProceduralModel") noexcept;

    void Destroy() noexcept;

    // 64-bit BDA
    [[nodiscard]] VkDeviceAddress GetVertexBufferAddress() const noexcept {
        return m_vertexBuffer ? m_vertexBuffer->GetDeviceAddress() : 0;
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

    // Geometry Counts
    [[nodiscard]] uint32_t GetTotalMeshlets() const noexcept { return m_totalMeshlets; }
    [[nodiscard]] uint32_t GetTotalVertices() const noexcept { return m_totalVertices; }
    [[nodiscard]] uint32_t GetTotalTriangles() const noexcept { return m_totalTriangles; }

    // Bounding Sphere & Automatic Camera Framing
    [[nodiscard]] const glm::vec3& GetBoundingCenter() const noexcept { return m_boundingCenter; }
    [[nodiscard]] float GetBoundingRadius() const noexcept { return m_boundingRadius; }
    [[nodiscard]] glm::vec3 GetInitialCameraPosition() const noexcept {
        return m_boundingCenter + glm::vec3(0.0f, m_boundingRadius * 0.4f, m_boundingRadius * 2.2f);
    }
    [[nodiscard]] std::string_view GetDebugName() const noexcept { return m_debugName; }

private:
    [[nodiscard]] std::expected<void, MeshletModelError> UploadGpuBuffers(
        const rhi::Context& context,
        const MeshletData& data
    ) noexcept;

    const rhi::Context* m_context = nullptr;

    std::unique_ptr<rhi::Buffer> m_vertexBuffer;
    std::unique_ptr<rhi::Buffer> m_meshletBuffer;
    std::unique_ptr<rhi::Buffer> m_meshletVerticesBuffer;
    std::unique_ptr<rhi::Buffer> m_meshletTrianglesBuffer;
    std::unique_ptr<rhi::Buffer> m_meshletBoundsBuffer;

    uint32_t m_totalMeshlets = 0;
    uint32_t m_totalVertices = 0;
    uint32_t m_totalTriangles = 0;

    glm::vec3 m_boundingCenter{ 0.0f };
    float m_boundingRadius = 0.0f;

    std::string m_debugName;
};

} // End of namespace vpx::renderer
