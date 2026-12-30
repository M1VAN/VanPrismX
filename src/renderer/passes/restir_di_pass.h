#pragma once

#include "renderer/scene/gpu_restir_types.h"
#include "renderer/targets/visibility_buffer.h"
#include "rhi/pipeline/bindless_heap.h"
#include "rhi/pipeline/compute_pipeline.h"
#include "rhi/resources/buffer.h"
#include "rhi/resources/image.h"
#include "rhi/vulkan/context.h"
#include "rhi/vulkan/tracy_gpu.h"

#include <volk.h>

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace vpx::renderer {

inline constexpr std::array<uint32_t, 3> k_ReciprocalReuseTexSizes = { 254u, 230u, 210u };

enum class RestirDiError : uint8_t {
    InvalidExtent,
    PipelineCreationFailed,
    ResourceCreationFailed,
    UploadFailed,
    BindlessRegistrationFailed
};

[[nodiscard]] std::string_view RestirDiErrorToString(RestirDiError error) noexcept;

// Pure CPU generator for tileable self-inverting RG8_SINT Reciprocal Reuse Textures.
// Satisfies offset(p + offset(p)) == -offset(p) for 100% of texels (width must be even and <= 254).
// Ref: Markus Kettunen et al., "Reciprocal Reuse, Vector Weights, and Adaptive Duplication Capping for ReSTIR"
// (NVIDIA Research, 2026), Sections 3.1-3.2, Equation 3.
[[nodiscard]] std::vector<int8_t> GenerateReciprocalReuseTexture(
    uint32_t width,
    float sigma = 10.0f,
    uint32_t seed = 0x51A7C0DEu
) noexcept;

struct RestirDiPassCreateInfo {
    std::filesystem::path shaderDir;
    VkDescriptorSetLayout bindlessSetLayout = VK_NULL_HANDLE;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    std::string_view debugName = "RestirDiPass";
};

struct RestirDiExecuteParams {
    VisibilityBuffer& visibilityBuffer;
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    VkDescriptorSet bindlessDescriptorSet = VK_NULL_HANDLE;
    VkDeviceAddress frameUniformsAddress = 0;
    VkExtent2D screenExtent{ 0, 0 };
    uint32_t frameCounter = 0u;
    bool visBufferAlreadyShaderRead = false;
    TracyVkCtx gpuProfileCtx = nullptr;
};

class RestirDiPass final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit RestirDiPass(PrivateToken) noexcept;
    ~RestirDiPass() { Destroy(); }

    RestirDiPass(const RestirDiPass&) = delete;
    RestirDiPass& operator=(const RestirDiPass&) = delete;
    RestirDiPass(RestirDiPass&& other) noexcept;
    RestirDiPass& operator=(RestirDiPass&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<RestirDiPass>, RestirDiError>
    Create(
        const rhi::Context& context,
        rhi::BindlessHeap& bindlessHeap,
        const RestirDiPassCreateInfo& info
    ) noexcept;

    void Destroy() noexcept;

    [[nodiscard]] std::expected<void, RestirDiError> Resize(uint32_t width, uint32_t height) noexcept;

    void InvalidateHistory() noexcept { m_historyValid = false; }

    void Execute(VkCommandBuffer cmd, const RestirDiExecuteParams& params) noexcept;

    [[nodiscard]] uint32_t GetDirectRadianceTexIdx() const noexcept {
        return m_directRadianceHandle.IsValid() ? m_directRadianceHandle.GetIndex() : 0u;
    }
    [[nodiscard]] uint32_t GetDuplicationMapTexIdx() const noexcept {
        return m_duplicationHandle.IsValid() ? m_duplicationHandle.GetIndex() : 0u;
    }
    [[nodiscard]] const rhi::Image* GetDirectRadianceImage() const noexcept {
        return m_directRadianceImage.get();
    }
    [[nodiscard]] uint32_t GetWidth() const noexcept { return m_width; }
    [[nodiscard]] uint32_t GetHeight() const noexcept { return m_height; }

private:
    [[nodiscard]] std::expected<void, RestirDiError> InitInternal(
        const rhi::Context& context,
        rhi::BindlessHeap& bindlessHeap,
        const RestirDiPassCreateInfo& info
    ) noexcept;

    [[nodiscard]] std::expected<void, RestirDiError> CreatePipelines(
        const RestirDiPassCreateInfo& info
    ) noexcept;

    [[nodiscard]] std::expected<void, RestirDiError> CreateReciprocalReuseTextures() noexcept;
    [[nodiscard]] std::expected<void, RestirDiError> CreateScreenResources(uint32_t width, uint32_t height) noexcept;
    void DestroyScreenResources() noexcept;

    const rhi::Context* m_context = nullptr;
    rhi::BindlessHeap* m_bindlessHeap = nullptr;
    std::string m_debugName;

    std::unique_ptr<rhi::ComputePipeline> m_presamplePipeline;
    std::unique_ptr<rhi::ComputePipeline> m_initialPipeline;
    std::unique_ptr<rhi::ComputePipeline> m_duplicationPipeline;
    std::unique_ptr<rhi::ComputePipeline> m_reusePipeline;

    std::unique_ptr<rhi::Buffer> m_presampledLightsBuffer;
    std::array<std::unique_ptr<rhi::Image>, 3> m_reciprocalReuseImages;

    // Screen-sized resources (recreated on Resize)
    std::unique_ptr<rhi::Buffer> m_initialReservoirs;
    std::array<std::unique_ptr<rhi::Buffer>, 2> m_historyReservoirs;
    std::array<std::unique_ptr<rhi::Image>, 2> m_seedImages;
    std::unique_ptr<rhi::Image> m_duplicationImage;
    std::unique_ptr<rhi::Image> m_directRadianceImage;
    rhi::TextureHandle m_duplicationHandle{};
    rhi::TextureHandle m_directRadianceHandle{};

    uint32_t m_width = 0u;
    uint32_t m_height = 0u;
    uint32_t m_pingPong = 0u;
    bool m_historyValid = false;
    bool m_seedInitialized = false;
};

} // namespace vpx::renderer
