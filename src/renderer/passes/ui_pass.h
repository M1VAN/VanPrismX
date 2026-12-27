#pragma once

#include "renderer/renderer_diagnostics.h"
#include "rhi/vulkan/context.h"
#include "rhi/vulkan/tracy_gpu.h"

#include <volk.h>

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>

namespace vpx::renderer {

enum class UiPassError : uint8_t {
    InitializationFailed
};

[[nodiscard]] std::string_view UiPassErrorToString(UiPassError error) noexcept;

struct UiPassParams {
    VkImage dstSwapchainImage = VK_NULL_HANDLE;
    VkImageView dstSwapchainImageView = VK_NULL_HANDLE;
    VkExtent2D screenExtent{ 0, 0 };
    bool enabled = true;
    UiRecordCallback recordUi{};
    TracyVkCtx gpuProfileCtx = nullptr;
};

struct UiPassCreateInfo {
    std::string_view debugName = "UiPass";
};

class UiPass final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit UiPass(PrivateToken) noexcept;
    ~UiPass() { Destroy(); }

    // Move-only RAII
    UiPass(const UiPass&) = delete;
    UiPass& operator=(const UiPass&) = delete;

    UiPass(UiPass&& other) noexcept;
    UiPass& operator=(UiPass&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<UiPass>, UiPassError>
    Create(const rhi::Context& context, const UiPassCreateInfo& info = {}) noexcept;

    void Destroy() noexcept;

    void Execute(VkCommandBuffer cmd, const UiPassParams& params) noexcept;

    [[nodiscard]] std::string_view GetDebugName() const noexcept { return m_debugName; }

private:
    const rhi::Context* m_context = nullptr;
    std::string m_debugName;
};

} // End of namespace vpx::renderer
