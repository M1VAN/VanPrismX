#pragma once

#include "renderer/scene/gpu_hash_grid.h"
#include "renderer/targets/visibility_buffer.h"
#include "rhi/pipeline/bindless_heap.h"
#include "rhi/pipeline/compute_pipeline.h"
#include "rhi/resources/buffer.h"
#include "rhi/resources/image.h"
#include "rhi/vulkan/context.h"
#include "rhi/vulkan/tracy_gpu.h"

#include <volk.h>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

namespace vpx::renderer {

enum class RtgiError : uint8_t {
    InvalidExtent,
    PipelineCreationFailed,
    ResourceCreationFailed,
    BindlessRegistrationFailed
};

[[nodiscard]] std::string_view RtgiErrorToString(RtgiError error) noexcept;

struct RtgiPassCreateInfo {
    std::filesystem::path shaderDir;
    VkDescriptorSetLayout bindlessSetLayout = VK_NULL_HANDLE;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    std::string_view debugName = "RtgiPass";
};

struct RtgiExecuteParams {
    VisibilityBuffer& visibilityBuffer;
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    VkDescriptorSet bindlessDescriptorSet = VK_NULL_HANDLE;
    VkDeviceAddress frameUniformsAddress = 0;
    VkExtent2D screenExtent{ 0, 0 };
    uint32_t frameCounter = 0u;
    bool enableHashGrid = true;
    bool visBufferAlreadyShaderRead = false;
    TracyVkCtx gpuProfileCtx = nullptr;
};

class RtgiPass final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit RtgiPass(PrivateToken) noexcept;
    ~RtgiPass() { Destroy(); }

    RtgiPass(const RtgiPass&) = delete;
    RtgiPass& operator=(const RtgiPass&) = delete;
    RtgiPass(RtgiPass&& other) noexcept;
    RtgiPass& operator=(RtgiPass&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<RtgiPass>, RtgiError>
    Create(
        const rhi::Context& context,
        rhi::BindlessHeap& bindlessHeap,
        const RtgiPassCreateInfo& info
    ) noexcept;

    void Destroy() noexcept;

    [[nodiscard]] std::expected<void, RtgiError> Resize(uint32_t width, uint32_t height) noexcept;

    // Requests GPU zero-fill of both 32 MiB SHaRC Hash Grid buffers on the next Execute() (call on model/HDRI swap).
    void RequestHashGridReset() noexcept { m_needsHashGridClear = true; }

    void Execute(VkCommandBuffer cmd, const RtgiExecuteParams& params) noexcept;

    [[nodiscard]] VkDeviceAddress GetHashGridAccumAddress() const noexcept {
        return m_hashGridAccumBuffer ? m_hashGridAccumBuffer->GetDeviceAddress() : 0u;
    }
    [[nodiscard]] VkDeviceAddress GetHashGridResolvedAddress() const noexcept {
        return m_hashGridResolvedBuffer ? m_hashGridResolvedBuffer->GetDeviceAddress() : 0u;
    }
    [[nodiscard]] uint32_t GetRawDiffuseGiTexIdx() const noexcept {
        return m_rawDiffuseHandle.IsValid() ? m_rawDiffuseHandle.GetIndex() : 0u;
    }
    [[nodiscard]] uint32_t GetRawSpecularGiTexIdx() const noexcept {
        return m_rawSpecularHandle.IsValid() ? m_rawSpecularHandle.GetIndex() : 0u;
    }
    [[nodiscard]] uint32_t GetGuideNormalDepthTexIdx() const noexcept {
        return m_guideHandle.IsValid() ? m_guideHandle.GetIndex() : 0u;
    }
    [[nodiscard]] uint32_t GetWidth() const noexcept { return m_width; }
    [[nodiscard]] uint32_t GetHeight() const noexcept { return m_height; }

private:
    [[nodiscard]] std::expected<void, RtgiError> InitInternal(
        const rhi::Context& context,
        rhi::BindlessHeap& bindlessHeap,
        const RtgiPassCreateInfo& info
    ) noexcept;

    [[nodiscard]] std::expected<void, RtgiError> CreatePipelines(const RtgiPassCreateInfo& info) noexcept;
    [[nodiscard]] std::expected<void, RtgiError> CreateScreenResources(uint32_t width, uint32_t height) noexcept;
    void DestroyScreenResources() noexcept;

    const rhi::Context* m_context = nullptr;
    rhi::BindlessHeap* m_bindlessHeap = nullptr;
    std::string m_debugName;

    std::unique_ptr<rhi::ComputePipeline> m_tracePipeline;
    std::unique_ptr<rhi::ComputePipeline> m_resolveHashGridPipeline;

    // 2 x 32 MiB SHaRC Spatial Hash Grid BDA buffers
    std::unique_ptr<rhi::Buffer> m_hashGridAccumBuffer;
    std::unique_ptr<rhi::Buffer> m_hashGridResolvedBuffer;

    // Screen-sized RGBA16F GI targets
    std::unique_ptr<rhi::Image> m_rawDiffuseGiImage;
    std::unique_ptr<rhi::Image> m_rawSpecularGiImage;
    std::unique_ptr<rhi::Image> m_guideNormalDepthImage;
    rhi::TextureHandle m_rawDiffuseHandle{};
    rhi::TextureHandle m_rawSpecularHandle{};
    rhi::TextureHandle m_guideHandle{};

    uint32_t m_width = 0u;
    uint32_t m_height = 0u;
    bool m_needsHashGridClear = true;
};

} // namespace vpx::renderer
