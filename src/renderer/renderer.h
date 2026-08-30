#pragma once

#include "rhi/vulkan/tracy_gpu.h"
#include "rhi/vulkan/context.h"
#include "core/platform/window.h"
#include "rhi/vulkan/swapchain.h"
#include "rhi/vulkan/frame_data.h"
#include "rhi/pipeline/pipeline.h"
#include "ui/imgui_layer.h"
#include "rhi/resources/buffer.h"

#include <volk.h>

#include <expected>
#include <memory>
#include <string_view>

namespace vpx::renderer {

enum class RendererError : uint8_t {
    InvalidWindow,
    ContextCreationFailed,
    SwapchainCreationFailed,
    FrameManagerCreationFailed,
    PipelineCreationFailed,
    UiCreationFailed,
    FrameBeginFailed,
    SubmitFailed
};

[[nodiscard]] std::string_view RendererErrorToString(RendererError error) noexcept;

struct RendererCreateInfo {
    const core::Window* window = nullptr;
    std::string_view appName = "VanPrismX Engine";
    bool vsync = true;
    bool enableValidationLayers = true;
};

struct alignas(16) Vertex {
    float position[4]; // (x, y, z, 1.0f)
    float color[4]; // (r, g, b, 1.0f)
};
static_assert(sizeof(Vertex) == 32, "Vertex must be 32 bytes");

struct alignas(8) MeshPushConstants {
    uint64_t vertexBufferAddress = 0; // 64-bit GPU pointer
};
static_assert(sizeof(MeshPushConstants) == 8, "MeshPushConstants must be 8 bytes");

class Renderer final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit Renderer(PrivateToken) noexcept;
    ~Renderer() { Shutdown(); }

    // Move-only  RAII semantics
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    Renderer(Renderer&& other) noexcept;
    Renderer& operator=(Renderer&& other) noexcept;

    // Factory Method: Returns either a fully valid Renderer Or a RendererError
    [[nodiscard]] static std::expected<std::unique_ptr<Renderer>, RendererError>
    Create(const RendererCreateInfo& info) noexcept;

    void Shutdown() noexcept;

    // Frame Execution Loop (Returns true = rendered, false = skipped/minimized)
    [[nodiscard]] std::expected<bool, RendererError> DrawFrame() noexcept;

    // Window Resize Notification
    void OnResize(uint32_t width, uint32_t height) noexcept;

    // Dynamic Clear Color Setup
    void SetClearColor(float r, float g, float b, float a = 1.0f) noexcept {
        m_clearColor = { .color { { r, g, b, a} } };
    }

    [[nodiscard]] VkClearValue GetClearColor() const noexcept { return m_clearColor; }

    // Dual Const / Non-Const Accessors
    [[nodiscard]] rhi::Context* GetContext() noexcept { return m_context.get(); }
    [[nodiscard]] const rhi::Context* GetContext() const noexcept { return m_context.get(); }

    [[nodiscard]] rhi::Swapchain* GetSwapchain() noexcept { return m_swapchain.get(); }
    [[nodiscard]] const rhi::Swapchain* GetSwapchain() const noexcept { return m_swapchain.get(); }

    [[nodiscard]] rhi::FrameManager* GetFrameManager() noexcept { return m_frameManager.get(); }
    [[nodiscard]] const rhi::FrameManager* GetFrameManager() const noexcept { return m_frameManager.get(); }

    [[nodiscard]] ui::ImGuiLayer* GetImGuiLayer() noexcept { return m_imguiLayer.get(); }
    [[nodiscard]] const ui::ImGuiLayer* GetImGuiLayer() const noexcept { return m_imguiLayer.get(); }


    [[nodiscard]] TracyVkCtx GetGpuProfilerContext() const noexcept { return m_tracyGpuCtx; }
private:
    std::expected<void, RendererError> InitInternal(const RendererCreateInfo& info) noexcept;

    const core::Window* m_window = nullptr;

    std::unique_ptr<rhi::Context> m_context;
    std::unique_ptr<rhi::Swapchain> m_swapchain;
    std::unique_ptr<rhi::FrameManager> m_frameManager;
    std::unique_ptr<rhi::Pipeline> m_meshPipeline;
    std::unique_ptr<rhi::Buffer> m_vertexBuffer;
    std::unique_ptr<ui::ImGuiLayer> m_imguiLayer;
    TracyVkCtx m_tracyGpuCtx = nullptr;

    VkClearValue m_clearColor{ .color = { { 0.1f, 0.1f, 0.15f, 1.0f } } }; // Default #1a1a24
    bool m_resized = false;

    std::chrono::high_resolution_clock::time_point m_lastFrameTime{};
    float m_frameTimeMs = 0.0f;
    float m_fps = 0.0f;
};

} // End of namespace vpx::renderer
