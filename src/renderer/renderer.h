#pragma once

#include "core/platform/input_state.h"
#include "core/platform/window.h"
#include "renderer/passes/dfg_lut_generator.h"
#include "renderer/passes/hdri_cubemap_generator.h"
#include "renderer/passes/hiz_pass.h"
#include "renderer/passes/resolve_pass.h"
#include "renderer/passes/restir_di_pass.h"
#include "renderer/passes/rtgi_pass.h"
#include "renderer/passes/shadow_ray_pass.h"
#include "renderer/passes/tonemap_pass.h"
#include "renderer/passes/ui_pass.h"
#include "renderer/passes/visibility_pass.h"
#include "renderer/renderer_diagnostics.h"
#include "renderer/scene/acceleration_structure_manager.h"
#include "renderer/scene/async_model_streamer.h"
#include "renderer/scene/camera.h"
#include "renderer/scene/frame_uniforms.h"
#include "renderer/scene/hiz_history_state.h"
#include "renderer/scene/meshlet_culler.h"
#include "renderer/scene/meshlet_model.h"
#include "renderer/targets/viewport_targets.h"
#include "rhi/pipeline/bindless_heap.h"
#include "rhi/vulkan/context.h"
#include "rhi/vulkan/frame_data.h"
#include "rhi/vulkan/swapchain.h"
#include "rhi/vulkan/tracy_gpu.h"
#include "rhi/vulkan/transfer_manager.h"

#include <volk.h>

#include <atomic>
#include <chrono>
#include <expected>
#include <filesystem>
#include <memory>
#include <string_view>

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
    std::filesystem::path initialModelPath = "assets/models/DragonDispersion.gltf";
    std::filesystem::path initialHdriPath;
    bool vsync = true;
    bool enableValidationLayers = true;
    bool forceValidationInRelease = false;
    bool requireValidationLayers = false;
    bool enableSyncValidation = false;
    bool enableGpuAssistedValidation = false;
    bool enableShaderPrintf = false;
    bool enableRayTracing = true;
    std::atomic<uint32_t>* validationErrorCounter = nullptr;
};

class Renderer final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit Renderer(PrivateToken) noexcept;
    ~Renderer();

    // Move-only RAII semantics
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    Renderer(Renderer&& other) noexcept;
    Renderer& operator=(Renderer&& other) noexcept;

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

    // Loads a .hdr or .exr equirectangular environment map into a bindless cubemap + Non-Uniform Z++ SAT.
    [[nodiscard]] bool LoadHdriEnvironment(const std::filesystem::path& hdriPath) noexcept;

    void OnResize(uint32_t width, uint32_t height) noexcept;

    void SetClearColor(float r, float g, float b, float a = 1.0f) noexcept {
        m_clearColor = { .color = { { r, g, b, a } } };
    }

    [[nodiscard]] VkClearValue GetClearColor() const noexcept { return m_clearColor; }

    [[nodiscard]] rhi::Context* GetContext() noexcept { return m_context.get(); }
    [[nodiscard]] const rhi::Context* GetContext() const noexcept { return m_context.get(); }

    [[nodiscard]] rhi::Swapchain* GetSwapchain() noexcept { return m_swapchain.get(); }
    [[nodiscard]] const rhi::Swapchain* GetSwapchain() const noexcept { return m_swapchain.get(); }

    [[nodiscard]] rhi::FrameManager* GetFrameManager() noexcept { return m_frameManager.get(); }
    [[nodiscard]] const rhi::FrameManager* GetFrameManager() const noexcept { return m_frameManager.get(); }

    [[nodiscard]] Camera& GetCamera() noexcept { return m_camera; }
    [[nodiscard]] const Camera& GetCamera() const noexcept { return m_camera; }

    [[nodiscard]] TracyVkCtx GetGpuProfilerContext() const noexcept { return m_tracyGpuCtx; }

private:
    [[nodiscard]] std::expected<void, RendererError> InitInternal(const RendererCreateInfo& info) noexcept;
    [[nodiscard]] std::expected<void, RendererError> InitRhi(const RendererCreateInfo& info) noexcept;
    [[nodiscard]] std::expected<void, RendererError> InitTargets() noexcept;
    [[nodiscard]] std::expected<void, RendererError> InitPasses() noexcept;
    [[nodiscard]] std::expected<void, RendererError> InitScene(const RendererCreateInfo& info) noexcept;

    void HandleResize(uint32_t width, uint32_t height) noexcept;
    void UpdateTimings() noexcept;

    void RecordRenderPasses(
        VkCommandBuffer cmd,
        uint32_t frameIndex,
        uint32_t imageIndex,
        const MeshletPushConstants& pushConstants,
        VkDeviceAddress frameUniformsAddr,
        uint32_t cullingFlags,
        const FrameHiZDecision& hizDecision,
        UiRecordCallback uiCallback
    ) noexcept;

    Camera m_camera;
    const core::Window* m_window = nullptr;
    core::JobSystem* m_jobSystem = nullptr;

    std::unique_ptr<rhi::Context> m_context;
    std::unique_ptr<rhi::Swapchain> m_swapchain;
    std::unique_ptr<rhi::FrameManager> m_frameManager;
    std::unique_ptr<rhi::TransferManager> m_transferManager;
    std::unique_ptr<rhi::BindlessHeap> m_bindlessHeap;
    std::unique_ptr<rhi::Buffer> m_frameUniformsBuffer;

    std::unique_ptr<ViewportTargets> m_targets;
    std::unique_ptr<VisibilityPass> m_visibilityPass;
    std::unique_ptr<HiZPass> m_hizPass;
    std::unique_ptr<ShadowRayPass> m_shadowRayPass;
    std::unique_ptr<RestirDiPass> m_restirDiPass;
    std::unique_ptr<RtgiPass> m_rtgiPass;
    std::unique_ptr<rhi::Image> m_accumHdrImage;
    std::unique_ptr<ResolvePass> m_resolvePass;
    std::unique_ptr<ToneMapPass> m_toneMapPass;
    std::unique_ptr<UiPass> m_uiPass;
    TracyVkCtx m_tracyGpuCtx = nullptr;
    DfgLutAsset m_dfgLut;
    HdriEnvironmentAsset m_hdriEnv;

    std::unique_ptr<MeshletModel> m_model;
    std::unique_ptr<AccelerationStructureManager> m_asManager;
    std::unique_ptr<AsyncModelStreamer> m_modelStreamer;
    std::unique_ptr<MeshletCuller> m_culler;
    HiZHistoryState m_hizHistory;

    uint32_t m_debugMode = 0;   // 0..8 PBR, 9..10 Hi-Z, 11 RT Shadow Mask, 15 RT MASK Heatmap
    uint32_t m_toneMapMode = 0; // 0: Khronos PBR Neutral, 1: AgX, 2: ACES
    float m_exposureEV = 0.0f;
    int32_t m_hizMipPreview = -1;
    uint32_t m_frameCounter = 0;
    float m_sunIntensity = 3.0f;
    float m_sunDiskAngleDeg = 0.0f;
    float m_terminatorFixStrength = 0.5f;
    bool m_enableRtShadows = true;
    bool m_enableTerminatorFix = true;
    bool m_enableRestirDi = true;
    bool m_enableRtgi = true;
    bool m_enableHashGrid = true;
    bool m_enableProgressiveAccum = false;
    uint32_t m_accumFrameCount = 0u;
    glm::mat4 m_lastAccumViewProj{ 0.0f };

    VkClearValue m_clearColor{ .color = { { 0.1f, 0.1f, 0.15f, 1.0f } } };
    bool m_resized = false;

    std::chrono::high_resolution_clock::time_point m_lastFrameTime{};
    float m_frameTimeMs = 0.0f;
    float m_fps = 0.0f;
    float m_totalTime = 0.0f;
};

} // End of namespace vpx::renderer
