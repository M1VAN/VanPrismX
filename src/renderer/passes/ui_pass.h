#pragma once

#include "rhi/vulkan/context.h"
#include "rhi/vulkan/tracy_gpu.h"

#include <volk.h>

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>

namespace vpx::ui {
class ImGuiLayer;
}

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
    TracyVkCtx gpuProfileCtx = nullptr;
};

struct UiPassCreateInfo {
    ui::ImGuiLayer* imguiLayer = nullptr;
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

    // Factory Method
    [[nodiscard]] static std::expected<std::unique_ptr<UiPass>, UiPassError>
    Create(const rhi::Context& context, const UiPassCreateInfo& info) noexcept;

    void Destroy() noexcept;

    // Non virtual execution
    void Execute(VkCommandBuffer cmd, const UiPassParams& params) noexcept;

    [[nodiscard]] std::string_view GetDebugName() const noexcept { return m_debugName; }
    [[nodiscard]] ui::ImGuiLayer* GetImGuiLayer() const noexcept { return m_imguiLayer; }

private:
    const rhi::Context* m_context = nullptr;
    ui::ImGuiLayer* m_imguiLayer = nullptr;
    std::string m_debugName;
};

} // End of namespace vpx::renderer
