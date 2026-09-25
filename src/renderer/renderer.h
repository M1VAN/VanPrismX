#pragma once

#include "rhi/vulkan/tracy_gpu.h"
#include "rhi/vulkan/context.h"
#include "core/platform/window.h"
#include "rhi/vulkan/swapchain.h"
#include "rhi/vulkan/frame_data.h"
#include "rhi/pipeline/pipeline.h"
#include "ui/imgui_layer.h"
#include "rhi/resources/buffer.h"
#include "renderer/scene/camera.h"

#include <volk.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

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

// 112 bytes: CPU-written, GPU Read-Only
struct alignas(16) GpuCullingParams {
    glm::vec4 frustumPlanes[6]; // 96 bytes
    glm::vec4 cameraPos;        // 16 bytes
};
static_assert(sizeof(GpuCullingParams) == 112, "GpuCullingParams must be exactly 112 bytes");
static_assert(offsetof(GpuCullingParams, frustumPlanes) == 0);
static_assert(offsetof(GpuCullingParams, cameraPos) == 96);

// Target for atomic increments (and future indirect draw commands)
struct alignas(4) GpuCullingOutputs {
    uint32_t visibleMeshlets = 0; // 4 bytes
};
static_assert(sizeof(GpuCullingOutputs) == 4, "GpuCullingOutputs must be exactly 4 bytes");

// 208-byte GPU PushConstant Block (16-byte aligned)
struct alignas(16) MeshletPushConstants {
    // 1. Matrices (128 bytes)
    glm::mat4 modelViewProjection; // 64 bytes (Clip space)
    glm::mat4 modelMatrix;         // 64 bytes (World space)

    // 2. 64-bit BDA Pointers (56 bytes)
    uint64_t vertexBufferAddress;     // 8 bytes (MeshVertex[])
    uint64_t meshletBufferAddress;    // 8 bytes (Meshlet[])
    uint64_t meshletVerticesAddress;  // 8 bytes (uint32_t[] indirection)
    uint64_t meshletTrianglesAddress; // 8 bytes (uint8_t[] micro-indices)
    uint64_t meshletBoundsAddress;    // 8 bytes (MeshletBounds[] for Task Shader culling)
    uint64_t cullingParamsAddress;    // 8 bytes
    uint64_t cullingOutputAddress;    // 8 bytes

    // 3. Scene & Culling Metadata (24 bytes)
    float time;               // 4 bytes (animated shaders / debug)
    uint32_t totalMeshlets;   // 4 bytes
    uint32_t instanceID;      // 4 bytes
    uint32_t materialID;      // 4 bytes
    uint32_t cullingFlags;  // 4 bytes (offset 200: Bit 0 = Frustum, Bit 1 = Cone, Bit 2 = Freeze)
    uint32_t _pad;          // 4 bytes (offset 204: rounds to 16B boundary)
};
static_assert(sizeof(MeshletPushConstants) == 208, "MeshletPushConstants must be 208 bytes");
static_assert(offsetof(MeshletPushConstants, modelViewProjection) == 0);
static_assert(offsetof(MeshletPushConstants, modelMatrix) == 64);
static_assert(offsetof(MeshletPushConstants, vertexBufferAddress) == 128);
static_assert(offsetof(MeshletPushConstants, cullingParamsAddress) == 168);
static_assert(offsetof(MeshletPushConstants, cullingOutputAddress) == 176);
static_assert(offsetof(MeshletPushConstants, time) == 184);
static_assert(offsetof(MeshletPushConstants, totalMeshlets) == 188);
static_assert(offsetof(MeshletPushConstants, instanceID) == 192);
static_assert(offsetof(MeshletPushConstants, materialID) == 196);
static_assert(offsetof(MeshletPushConstants, cullingFlags) == 200);
static_assert(offsetof(MeshletPushConstants, _pad) == 204);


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

    // Camera Accessors
    [[nodiscard]] Camera& GetCamera() noexcept { return m_camera; }
    [[nodiscard]] const Camera& GetCamera() const noexcept { return m_camera; }

    [[nodiscard]] TracyVkCtx GetGpuProfilerContext() const noexcept { return m_tracyGpuCtx; }
private:
    std::expected<void, RendererError> InitInternal(const RendererCreateInfo& info) noexcept;

    Camera m_camera;

    const core::Window* m_window = nullptr;

    std::unique_ptr<rhi::Context> m_context;
    std::unique_ptr<rhi::Swapchain> m_swapchain;
    std::unique_ptr<rhi::FrameManager> m_frameManager;
    std::unique_ptr<rhi::Pipeline> m_meshPipeline;
    std::unique_ptr<ui::ImGuiLayer> m_imguiLayer;
    TracyVkCtx m_tracyGpuCtx = nullptr;

    // GPU Meshlet BDA Buffers
    std::unique_ptr<rhi::Buffer> m_vertexBuffer;
    std::unique_ptr<rhi::Buffer> m_meshletBuffer;
    std::unique_ptr<rhi::Buffer> m_meshletVerticesBuffer;
    std::unique_ptr<rhi::Buffer> m_meshletTrianglesBuffer;
    std::unique_ptr<rhi::Buffer> m_meshletBoundsBuffer;
    uint32_t m_totalMeshlets = 0;

    // GPU Culling Buffers & Telemetry
    std::unique_ptr<rhi::Buffer> m_cullingParamsBuffer;
    std::unique_ptr<rhi::Buffer> m_cullingOutputBuffer;
    bool m_enableFrustumCulling = true;
    bool m_enableConeCulling = true;
    bool m_freezeCullingView = false;
    GpuCullingParams m_frozenCullingParams{};
    uint32_t m_visibleMeshlets = 0;

    VkClearValue m_clearColor{ .color = { { 0.1f, 0.1f, 0.15f, 1.0f } } }; // Default #1a1a24
    bool m_resized = false;

    std::chrono::high_resolution_clock::time_point m_lastFrameTime{};
    float m_frameTimeMs = 0.0f;
    float m_fps = 0.0f;
    float m_totalTime = 0.0f; // Elapse time for animation / debug
};

} // End of namespace vpx::renderer
