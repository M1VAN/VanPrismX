#pragma once

#include "rhi/vulkan/tracy_gpu.h"
#include "rhi/vulkan/context.h"
#include "core/platform/window.h"
#include "rhi/vulkan/swapchain.h"
#include "rhi/vulkan/frame_data.h"
#include "rhi/vulkan/transfer_manager.h"
#include "rhi/pipeline/bindless_heap.h"
#include "rhi/pipeline/pipeline.h"
#include "core/platform/input_state.h"
#include "renderer/renderer_diagnostics.h"
#include "renderer/scene/camera.h"
#include "renderer/scene/frame_uniforms.h"
#include "renderer/scene/meshlet_model.h"
#include "renderer/scene/meshlet_culler.h"
#include "renderer/passes/resolve_pass.h"
#include "renderer/passes/dfg_lut_generator.h"
#include "renderer/targets/visibility_buffer.h"
#include "renderer/targets/hdr_color_buffer.h"
#include "renderer/targets/hiz_pyramid.h"
#include "renderer/passes/visibility_pass.h"
#include "renderer/passes/hiz_pass.h"
#include "renderer/passes/tonemap_pass.h"
#include "renderer/passes/ui_pass.h"

#include <volk.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <array>
#include <atomic>
#include <expected>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

namespace vpx::core {
class JobSystem;
} // namespace vpx::core

namespace vpx::renderer {

enum class RendererError : uint8_t {
    InvalidWindow,
    InitializationFailed,
    ContextCreationFailed,
    SwapchainCreationFailed,
    FrameManagerCreationFailed,
    PipelineCreationFailed,
    FrameBeginFailed,
    SubmitFailed,
};

[[nodiscard]] std::string_view RendererErrorToString(RendererError error) noexcept;

struct RendererCreateInfo {
    const core::Window* window = nullptr;
    core::JobSystem* jobSystem = nullptr;
    std::string_view appName = "VanPrismX Engine";
    bool vsync = true;
    bool enableValidationLayers = true;
    bool forceValidationInRelease = false;
    bool requireValidationLayers = false;
    bool enableSyncValidation = false;
    bool enableGpuAssistedValidation = false;
    bool enableShaderPrintf = false;
    std::atomic<uint32_t>* validationErrorCounter = nullptr;
};

class Renderer final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit Renderer(PrivateToken) noexcept;
    ~Renderer();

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
    [[nodiscard]] std::expected<bool, RendererError> DrawFrame(
        const core::InputState& input = {},
        UiRecordCallback uiCallback = {}
    ) noexcept;

    // Diagnostics & Settings Bridge (decouples renderer from ui/)
    [[nodiscard]] RendererStats GetStats() const noexcept;
    [[nodiscard]] RendererSettings GetSettings() const noexcept;
    void ApplySettings(const RendererSettings& settings) noexcept;

    // Non-blocking 4-stage async model load (I/O parse -> parallel meshlet bake -> DMA -> graphics acquire/swap)
    void RequestModelLoadAsync(const std::filesystem::path& gltfPath) noexcept;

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

    // Camera Accessors
    [[nodiscard]] Camera& GetCamera() noexcept { return m_camera; }
    [[nodiscard]] const Camera& GetCamera() const noexcept { return m_camera; }

    [[nodiscard]] TracyVkCtx GetGpuProfilerContext() const noexcept { return m_tracyGpuCtx; }
private:
    std::expected<void, RendererError> InitInternal(const RendererCreateInfo& info) noexcept;

    void HandleResize(uint32_t width, uint32_t height) noexcept;

    void UpdateTimings() noexcept;

    void RecordRenderPasses(
        VkCommandBuffer cmd,
        uint32_t frameIndex,
        uint32_t imageIndex,
        const MeshletPushConstants& pushConstants,
        VkDeviceAddress frameUniformsAddr,
        uint32_t cullingFlags,
        bool runCulling,
        bool runTwoPhase,
        bool buildEndOfFrameHiZ,
        UiRecordCallback uiCallback
    ) noexcept;

    void InvalidateHiZHistory() noexcept {
        m_historyValid = false;
    }

    Camera m_camera;

    const core::Window* m_window = nullptr;
    core::JobSystem* m_jobSystem = nullptr;

    std::unique_ptr<rhi::Context> m_context;
    std::unique_ptr<rhi::Swapchain> m_swapchain;
    std::unique_ptr<rhi::FrameManager> m_frameManager;
    std::unique_ptr<rhi::TransferManager> m_transferManager;
    std::unique_ptr<rhi::BindlessHeap> m_bindlessHeap;
    std::unique_ptr<rhi::Buffer> m_frameUniformsBuffer;
    std::unique_ptr<VisibilityPass> m_visibilityPass;
    std::unique_ptr<HiZPass> m_hizPass;
    std::unique_ptr<ResolvePass> m_resolvePass;
    std::unique_ptr<ToneMapPass> m_toneMapPass;
    std::unique_ptr<UiPass> m_uiPass;
    TracyVkCtx m_tracyGpuCtx = nullptr;
    DfgLutAsset m_dfgLut;

    // Scene & GPU-Driven Culling
    std::unique_ptr<MeshletModel> m_model;
    std::array<std::unique_ptr<MeshletModel>, rhi::k_MaxFramesInFlight> m_retiredModels;
    std::vector<VkBuffer> m_pendingAcquireBuffers;
    std::vector<rhi::PendingImageAcquire> m_pendingAcquireImages;

    struct AsyncLoadState;
    std::unique_ptr<AsyncLoadState> m_asyncState;

    std::unique_ptr<MeshletCuller> m_culler;

    // Render Targets
    std::unique_ptr<VisibilityBuffer> m_visibilityBuffer;
    std::unique_ptr<HdrColorBuffer> m_hdrSceneColor;
    std::unique_ptr<HiZPyramid> m_hizPyramid;
    uint32_t m_debugMode = 0;   // 0..8 existing, 9: Hi-Z Mip Preview
    uint32_t m_toneMapMode = 0; // 0: Khronos PBR Neutral, 1: AgX, 2: ACES
    float m_exposureEV = 0.0f;
    int32_t m_hizMipPreview = -1;

    // Two-Phase Hi-Z Occlusion Culling & Previous-Frame History (Variant B)
    glm::mat4 m_prevView{ 1.0f };
    glm::mat4 m_prevViewProj{ 1.0f };
    glm::vec4 m_prevProjParams{ 0.0f };
    bool m_historyValid = false;
    bool m_enableHiZ = true;
    bool m_enableTwoPhase = true;
    bool m_hasValidCullData = false;
    bool m_frozenHadPhase2 = false;

    VkClearValue m_clearColor{ .color = { { 0.1f, 0.1f, 0.15f, 1.0f } } }; // Default #1a1a24
    bool m_resized = false;

    std::chrono::high_resolution_clock::time_point m_lastFrameTime{};
    float m_frameTimeMs = 0.0f;
    float m_fps = 0.0f;
    float m_totalTime = 0.0f; // Elapse time for animation / debug
};

} // End of namespace vpx::renderer
