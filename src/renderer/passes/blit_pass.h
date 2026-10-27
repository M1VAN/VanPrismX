#pragma once

#include "rhi/vulkan/context.h"
#include "rhi/vulkan/tracy_gpu.h"
#include "renderer/targets/hdr_color_buffer.h"

#include <volk.h>

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>

namespace vpx::renderer {

enum class BlitPassError : uint8_t {
    InitializationFailed
};

[[nodiscard]] std::string_view BlitPassErrorToString(BlitPassError error) noexcept;

struct BlitPassParams {
    HdrColorBuffer& srcHdrColor;
    VkImage dstSwapchainImage = VK_NULL_HANDLE;
    VkExtent2D dstExtent{ 0, 0 };
    VkFilter filter = VK_FILTER_NEAREST;
    TracyVkCtx gpuProfileCtx = nullptr;
};

struct BlitPassCreateInfo {
    std::string_view debugName = "BlitPass";
};

class BlitPass final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit BlitPass(PrivateToken) noexcept;
    ~BlitPass() { Destroy(); }

    // Move-only RAII
    BlitPass(const BlitPass&) = delete;
    BlitPass& operator=(const BlitPass&) = delete;

    BlitPass(BlitPass&& other) noexcept;
    BlitPass& operator=(BlitPass&& other) noexcept;

    // Factory method
    [[nodiscard]] static std::expected<std::unique_ptr<BlitPass>, BlitPassError>
    Create(const rhi::Context& context, const BlitPassCreateInfo& info = {}) noexcept;

    void Destroy() noexcept;

    // Non-virtual execution
    void Execute(VkCommandBuffer cmd, const BlitPassParams& params) noexcept;

    [[nodiscard]] std::string_view GetDebugName() const noexcept { return m_debugName; }

private:
    [[nodiscard]] std::expected<void, BlitPassError> InitInternal(
    const rhi::Context& context,
    const BlitPassCreateInfo& info
    ) noexcept;

    const rhi::Context* m_context = nullptr;
    std::string m_debugName;
};

} // End of namespace vpx::renderer
