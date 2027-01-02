#include "renderer/renderer.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "core/threading/job_system.h"
#include "rhi/vulkan/barriers.h"
#include "rhi/vulkan/vk_check.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace vpx::renderer {

std::string_view RendererErrorToString(RendererError error) noexcept {
    switch (error) {
        case RendererError::InvalidWindow: return "Invalid Window Pointer Provided";
        case RendererError::InitializationFailed: return "Renderer Initialization Failed";
        case RendererError::ContextCreationFailed: return "Vulkan Context Creation Failed";
        case RendererError::SwapchainCreationFailed: return "Vulkan Swapchain Creation Failed";
        case RendererError::FrameManagerCreationFailed: return "FrameManager Creation Failed";
        case RendererError::PipelineCreationFailed: return "Pipeline Creation Failed";
        case RendererError::FrameBeginFailed: return "Frame Begin Failed";
        case RendererError::SubmitFailed: return "Queue Submit Failed";
    }
    return "Unknown Renderer Error";
}

Renderer::Renderer(PrivateToken) noexcept {}
Renderer::~Renderer() { Shutdown(); }

Renderer::Renderer(Renderer&& other) noexcept
    : m_camera(other.m_camera)
    , m_window(std::exchange(other.m_window, nullptr))
    , m_jobSystem(std::exchange(other.m_jobSystem, nullptr))
    , m_context(std::move(other.m_context))
    , m_swapchain(std::move(other.m_swapchain))
    , m_frameManager(std::move(other.m_frameManager))
    , m_transferManager(std::move(other.m_transferManager))
    , m_bindlessHeap(std::move(other.m_bindlessHeap))
    , m_frameUniformsBuffer(std::move(other.m_frameUniformsBuffer))
    , m_targets(std::move(other.m_targets))
    , m_visibilityPass(std::move(other.m_visibilityPass))
    , m_hizPass(std::move(other.m_hizPass))
    , m_shadowRayPass(std::move(other.m_shadowRayPass))
    , m_restirDiPass(std::move(other.m_restirDiPass))
    , m_rtgiPass(std::move(other.m_rtgiPass))
    , m_accumHdrImage(std::move(other.m_accumHdrImage))
    , m_resolvePass(std::move(other.m_resolvePass))
    , m_toneMapPass(std::move(other.m_toneMapPass))
    , m_uiPass(std::move(other.m_uiPass))
    , m_tracyGpuCtx(std::exchange(other.m_tracyGpuCtx, nullptr))
    , m_dfgLut(std::move(other.m_dfgLut))
    , m_hdriEnv(std::move(other.m_hdriEnv))
    , m_model(std::move(other.m_model))
    , m_asManager(std::move(other.m_asManager))
    , m_modelStreamer(std::move(other.m_modelStreamer))
    , m_culler(std::move(other.m_culler))
    , m_hizHistory(other.m_hizHistory)
    , m_debugMode(other.m_debugMode)
    , m_toneMapMode(other.m_toneMapMode)
    , m_exposureEV(other.m_exposureEV)
    , m_hizMipPreview(other.m_hizMipPreview)
    , m_frameCounter(std::exchange(other.m_frameCounter, 0u))
    , m_sunIntensity(other.m_sunIntensity)
    , m_sunDiskAngleDeg(other.m_sunDiskAngleDeg)
    , m_terminatorFixStrength(other.m_terminatorFixStrength)
    , m_enableRtShadows(other.m_enableRtShadows)
    , m_enableTerminatorFix(other.m_enableTerminatorFix)
    , m_enableRestirDi(other.m_enableRestirDi)
    , m_enableRtgi(other.m_enableRtgi)
    , m_enableHashGrid(other.m_enableHashGrid)
    , m_enableProgressiveAccum(other.m_enableProgressiveAccum)
    , m_accumFrameCount(std::exchange(other.m_accumFrameCount, 0u))
    , m_lastAccumViewProj(other.m_lastAccumViewProj)
    , m_clearColor(other.m_clearColor)
    , m_resized(std::exchange(other.m_resized, false))
    , m_lastFrameTime(other.m_lastFrameTime)
    , m_frameTimeMs(other.m_frameTimeMs)
    , m_fps(other.m_fps)
    , m_totalTime(std::exchange(other.m_totalTime, 0.0f)) {
    other.m_hizHistory.ResetForNewScene();
}

Renderer& Renderer::operator=(Renderer&& other) noexcept {
    if (this != &other) {
        Shutdown();
        m_camera = other.m_camera;
        m_window = std::exchange(other.m_window, nullptr);
        m_jobSystem = std::exchange(other.m_jobSystem, nullptr);
        m_context = std::move(other.m_context);
        m_swapchain = std::move(other.m_swapchain);
        m_frameManager = std::move(other.m_frameManager);
        m_transferManager = std::move(other.m_transferManager);
        m_bindlessHeap = std::move(other.m_bindlessHeap);
        m_frameUniformsBuffer = std::move(other.m_frameUniformsBuffer);
        m_targets = std::move(other.m_targets);
        m_visibilityPass = std::move(other.m_visibilityPass);
        m_hizPass = std::move(other.m_hizPass);
        m_shadowRayPass = std::move(other.m_shadowRayPass);
        m_restirDiPass = std::move(other.m_restirDiPass);
        m_rtgiPass = std::move(other.m_rtgiPass);
        m_accumHdrImage = std::move(other.m_accumHdrImage);
        m_resolvePass = std::move(other.m_resolvePass);
        m_toneMapPass = std::move(other.m_toneMapPass);
        m_uiPass = std::move(other.m_uiPass);
        m_tracyGpuCtx = std::exchange(other.m_tracyGpuCtx, nullptr);
        m_dfgLut = std::move(other.m_dfgLut);
        m_hdriEnv = std::move(other.m_hdriEnv);
        m_model = std::move(other.m_model);
        m_asManager = std::move(other.m_asManager);
        m_modelStreamer = std::move(other.m_modelStreamer);
        m_culler = std::move(other.m_culler);
        m_hizHistory = other.m_hizHistory;
        m_debugMode = other.m_debugMode;
        m_toneMapMode = other.m_toneMapMode;
        m_exposureEV = other.m_exposureEV;
        m_hizMipPreview = other.m_hizMipPreview;
        m_frameCounter = std::exchange(other.m_frameCounter, 0u);
        m_sunIntensity = other.m_sunIntensity;
        m_sunDiskAngleDeg = other.m_sunDiskAngleDeg;
        m_terminatorFixStrength = other.m_terminatorFixStrength;
        m_enableRtShadows = other.m_enableRtShadows;
        m_enableTerminatorFix = other.m_enableTerminatorFix;
        m_enableRestirDi = other.m_enableRestirDi;
        m_enableRtgi = other.m_enableRtgi;
        m_enableHashGrid = other.m_enableHashGrid;
        m_enableProgressiveAccum = other.m_enableProgressiveAccum;
        m_accumFrameCount = std::exchange(other.m_accumFrameCount, 0u);
        m_lastAccumViewProj = other.m_lastAccumViewProj;
        m_clearColor = other.m_clearColor;
        m_resized = std::exchange(other.m_resized, false);
        m_lastFrameTime = other.m_lastFrameTime;
        m_frameTimeMs = other.m_frameTimeMs;
        m_fps = other.m_fps;
        m_totalTime = std::exchange(other.m_totalTime, 0.0f);
        other.m_hizHistory.ResetForNewScene();
    }
    return *this;
}

void Renderer::Shutdown() noexcept {
    if (!m_context && !m_window && !m_transferManager) return;

    // 0. Drain in-flight async I/O model loads BEFORE waiting on GPU or destroying Vulkan handles
    if (m_modelStreamer) {
        m_modelStreamer->DrainInFlight();
    }

    // 1. Wait for GPU to finish all in-flight rendering work
    if (m_context && m_context->GetDevice() != VK_NULL_HANDLE) {
        VPX_VK_CHECK(vkDeviceWaitIdle(m_context->GetDevice()), "vkDeviceWaitIdle (Renderer::Shutdown)");
    }

    // 2. Destroy Tracy GPU Profiler Context
    if (m_tracyGpuCtx != nullptr) {
        rhi::DestroyGpuProfilerContext(m_tracyGpuCtx);
        m_tracyGpuCtx = nullptr;
    }

    // 3. Destroy GPU scene & target resources while VMA allocator is alive
    m_culler.reset();
    m_asManager.reset();
    m_model.reset();
    if (m_modelStreamer) {
        m_modelStreamer->ClearGpuResources();
    }
    m_rtgiPass.reset();
    m_restirDiPass.reset();
    m_accumHdrImage.reset();
    m_hdriEnv = {};
    m_dfgLut.image.reset();
    m_dfgLut.handle = {};
    m_frameUniformsBuffer.reset();
    m_hizPass.reset();
    m_targets.reset();
    m_bindlessHeap.reset();

    // 4. Destroy Graphics & Compute Passes
    m_visibilityPass.reset();
    m_shadowRayPass.reset();
    m_resolvePass.reset();
    m_toneMapPass.reset();
    m_uiPass.reset();

    // 5. Destroy Streamer, FrameManager, TransferManager, Swapchain, Context in strict reverse order
    m_modelStreamer.reset();
    m_frameManager.reset();
    m_transferManager.reset();
    m_swapchain.reset();
    m_context.reset();

    m_hizHistory.ResetForNewScene();
    m_resized = false;
    m_totalTime = 0.0f;
    m_frameTimeMs = 0.0f;
    m_fps = 0.0f;
    m_window = nullptr;
    m_jobSystem = nullptr;

    VPX_LOG_INFO(Render, "Renderer shut down successfully");
}

std::expected<std::unique_ptr<Renderer>, RendererError>
Renderer::Create(const RendererCreateInfo& info) noexcept {
    if (!info.window) {
        VPX_LOG_ERROR(Render, "Renderer::Create failed: Null window provided");
        return std::unexpected(RendererError::InvalidWindow);
    }

    auto renderer = std::make_unique<Renderer>(PrivateToken{});
    if (auto result = renderer->InitInternal(info); !result.has_value()) {
        return std::unexpected(result.error());
    }
    return renderer;
}

std::expected<void, RendererError> Renderer::InitInternal(const RendererCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("Renderer::InitInternal", ::vpx::profile_color::k_Renderer);
    m_window = info.window;
    m_jobSystem = info.jobSystem;

    if (m_window) {
        const float aspect = static_cast<float>(m_window->GetWidth()) /
                             static_cast<float>(m_window->GetHeight() > 0 ? m_window->GetHeight() : 1);
        m_camera.SetAspect(aspect);
    }

    if (auto res = InitRhi(info); !res.has_value()) return std::unexpected(res.error());
    if (auto res = InitTargets(); !res.has_value()) return std::unexpected(res.error());
    if (auto res = InitPasses(); !res.has_value()) return std::unexpected(res.error());
    if (auto res = InitScene(info); !res.has_value()) return std::unexpected(res.error());

    VkCommandBuffer initCmd = m_frameManager->GetCurrentFrame().mainCommandBuffer;
    m_tracyGpuCtx = rhi::CreateGpuProfilerContext(
        m_context->GetPhysicalDevice(),
        m_context->GetDevice(),
        m_context->GetGraphicsQueue(),
        initCmd
    );

    m_hizHistory.ResetForNewScene();
    VPX_LOG_INFO(Render, "Renderer initialized successfully");
    return {};
}

std::expected<void, RendererError> Renderer::InitRhi(const RendererCreateInfo& info) noexcept {
    auto contextRes = rhi::Context::Create(rhi::ContextCreateInfo{
        .window = m_window,
        .requiredInstanceExtensions = m_window ? m_window->GetRequiredVulkanInstanceExtensions() : std::span<const char* const>{},
        .appName = info.appName,
        .enableValidationLayers = info.enableValidationLayers,
        .forceValidationInRelease = info.forceValidationInRelease,
        .requireValidationLayers = info.requireValidationLayers,
        .enableSyncValidation = info.enableSyncValidation,
        .enableGpuAssistedValidation = info.enableGpuAssistedValidation,
        .enableShaderPrintf = info.enableShaderPrintf,
        .enableRayTracing = info.enableRayTracing,
        .validationErrorCounter = info.validationErrorCounter
    });
    if (!contextRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create Vulkan Context: {}", rhi::ContextErrorToString(contextRes.error()));
        return std::unexpected(RendererError::ContextCreationFailed);
    }
    m_context = std::move(contextRes.value());

    auto swapchainRes = rhi::Swapchain::Create(rhi::SwapchainCreateInfo{
        .context = m_context.get(),
        .window = m_window,
        .vsync = info.vsync
    });
    if (!swapchainRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create Swapchain: {}", rhi::SwapchainErrorToString(swapchainRes.error()));
        return std::unexpected(RendererError::SwapchainCreationFailed);
    }
    m_swapchain = std::move(swapchainRes.value());

    auto frameRes = rhi::FrameManager::Create(m_context.get());
    if (!frameRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create FrameManager: {}", rhi::FrameErrorToString(frameRes.error()));
        return std::unexpected(RendererError::FrameManagerCreationFailed);
    }
    m_frameManager = std::move(frameRes.value());

    auto transferRes = rhi::TransferManager::Create({ .context = m_context.get() });
    if (!transferRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create TransferManager: {}", rhi::TransferErrorToString(transferRes.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_transferManager = std::move(transferRes.value());

    auto bindlessRes = rhi::BindlessHeap::Create(*m_context);
    if (!bindlessRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create BindlessHeap: {}", rhi::BindlessErrorToString(bindlessRes.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_bindlessHeap = std::move(bindlessRes.value());

    auto dfgRes = GenerateDfgLut(*m_context, *m_bindlessHeap, std::filesystem::path(VPX_SHADER_DIR) / "dfg_lut.comp.spv");
    if (!dfgRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to generate DFG BRDF LUT: {}", DfgLutErrorToString(dfgRes.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_dfgLut = std::move(dfgRes.value());

    auto frameUboRes = rhi::Buffer::Create({
        .context = m_context.get(),
        .size = rhi::k_MaxFramesInFlight * k_FrameUniformsSlotStride,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = "FrameUniforms_RingBuffer"
    });
    if (!frameUboRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create FrameUniforms ring buffer: {}", rhi::BufferErrorToString(frameUboRes.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_frameUniformsBuffer = std::move(frameUboRes.value());
    return {};
}

std::expected<void, RendererError> Renderer::InitTargets() noexcept {
    const VkExtent2D extent = m_swapchain->GetExtent();
    auto targetsRes = ViewportTargets::Create(*m_context, *m_bindlessHeap, extent.width, extent.height);
    if (!targetsRes.has_value()) {
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_targets = std::move(targetsRes.value());
    return {};
}

std::expected<void, RendererError> Renderer::InitPasses() noexcept {
    const std::filesystem::path shaderDir(VPX_SHADER_DIR);

    auto visPassRes = VisibilityPass::Create(*m_context, {
        .meshShaderPath = shaderDir / "meshlet.mesh.spv",
        .fragmentShaderPath = shaderDir / "meshlet.frag.spv",
        .maskMeshShaderPath = shaderDir / "meshlet_mask.mesh.spv",
        .maskFragmentShaderPath = shaderDir / "meshlet_mask.frag.spv",
        .bindlessSetLayout = m_bindlessHeap->GetLayout(),
        .colorFormat = VisibilityBuffer::k_Format,
        .depthFormat = m_swapchain->GetDepthFormat(),
        .debugName = "VisibilityPass"
    });
    if (!visPassRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create VisibilityPass: {}", VisibilityPassErrorToString(visPassRes.error()));
        return std::unexpected(RendererError::PipelineCreationFailed);
    }
    m_visibilityPass = std::move(visPassRes.value());

    auto hizPassRes = HiZPass::Create(*m_context, {
        .mip0ShaderPath = shaderDir / "hiz_mip0.comp.spv",
        .downsampleShaderPath = shaderDir / "hiz_downsample.comp.spv",
        .debugName = "MainHiZPass"
    });
    if (!hizPassRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create HiZPass: {}", HiZPassErrorToString(hizPassRes.error()));
        return std::unexpected(RendererError::PipelineCreationFailed);
    }
    m_hizPass = std::move(hizPassRes.value());

    if (m_context->GetGpuInfo().rayTracing.rayQuerySupported) {
        auto shadowPassRes = ShadowRayPass::Create(*m_context, {
            .shaderPath = shaderDir / "shadow_ray.comp.spv",
            .bindlessSetLayout = m_bindlessHeap->GetLayout(),
            .debugName = "MainShadowRayPass"
        });
        if (!shadowPassRes.has_value()) {
            VPX_LOG_FATAL(Render, "Failed to create ShadowRayPass: {}",
                          ShadowRayPassErrorToString(shadowPassRes.error()));
            return std::unexpected(RendererError::PipelineCreationFailed);
        }
        m_shadowRayPass = std::move(shadowPassRes.value());

        const VkExtent2D swapExtent = m_swapchain->GetExtent();
        auto restirPassRes = RestirDiPass::Create(*m_context, *m_bindlessHeap, {
            .shaderDir = shaderDir,
            .bindlessSetLayout = m_bindlessHeap->GetLayout(),
            .width = swapExtent.width,
            .height = swapExtent.height,
            .debugName = "MainRestirDiPass"
        });
        if (!restirPassRes.has_value()) {
            VPX_LOG_FATAL(Render, "Failed to create RestirDiPass: {}",
                          RestirDiErrorToString(restirPassRes.error()));
            return std::unexpected(RendererError::PipelineCreationFailed);
        }
        m_restirDiPass = std::move(restirPassRes.value());

        auto rtgiPassRes = RtgiPass::Create(*m_context, *m_bindlessHeap, {
            .shaderDir = shaderDir,
            .bindlessSetLayout = m_bindlessHeap->GetLayout(),
            .width = swapExtent.width,
            .height = swapExtent.height,
            .debugName = "MainRtgiPass"
        });
        if (!rtgiPassRes.has_value()) {
            VPX_LOG_FATAL(Render, "Failed to create RtgiPass: {}", RtgiErrorToString(rtgiPassRes.error()));
            return std::unexpected(RendererError::PipelineCreationFailed);
        }
        m_rtgiPass = std::move(rtgiPassRes.value());
    }

    {
        const VkExtent2D swapExtent = m_swapchain->GetExtent();
        auto accumRes = rhi::Image::Create({
            .context = m_context.get(),
            .width = swapExtent.width,
            .height = swapExtent.height,
            .mipLevels = 1u,
            .format = VK_FORMAT_R32G32B32A32_SFLOAT,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT,
            .debugName = "ProgressiveAccum_RGBA32F"
        });
        if (!accumRes.has_value()) {
            VPX_LOG_FATAL(Render, "Failed to create Progressive Accumulation image");
            return std::unexpected(RendererError::InitializationFailed);
        }
        m_accumHdrImage = std::move(accumRes.value());
    }

    auto resolvePassRes = ResolvePass::Create(*m_context, {
        .shaderPath = shaderDir / "visbuffer_resolve.comp.spv",
        .bindlessSetLayout = m_bindlessHeap->GetLayout(),
        .debugName = "VisibilityResolvePass"
    });
    if (!resolvePassRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create ResolvePass: {}", ResolvePassErrorToString(resolvePassRes.error()));
        return std::unexpected(RendererError::PipelineCreationFailed);
    }
    m_resolvePass = std::move(resolvePassRes.value());

    auto toneMapPassRes = ToneMapPass::Create(*m_context, {
        .meshShaderPath = shaderDir / "fullscreen.mesh.spv",
        .fragmentShaderPath = shaderDir / "tonemap.frag.spv",
        .colorFormat = m_swapchain->GetImageFormat(),
        .debugName = "HdrToneMapPass"
    });
    if (!toneMapPassRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create ToneMapPass: {}", ToneMapPassErrorToString(toneMapPassRes.error()));
        return std::unexpected(RendererError::PipelineCreationFailed);
    }
    m_toneMapPass = std::move(toneMapPassRes.value());

    auto uiPassRes = UiPass::Create(*m_context, { .debugName = "ImGuiUiPass" });
    if (!uiPassRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create UiPass: {}", UiPassErrorToString(uiPassRes.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_uiPass = std::move(uiPassRes.value());
    return {};
}

std::expected<void, RendererError> Renderer::InitScene(const RendererCreateInfo& info) noexcept {
    m_modelStreamer = std::make_unique<AsyncModelStreamer>(
        *m_context, *m_transferManager, m_bindlessHeap.get(), m_jobSystem
    );

    auto modelRes = MeshletModel::LoadFromFile(
        *m_context,
        *m_transferManager,
        m_bindlessHeap.get(),
        info.initialModelPath,
        m_jobSystem
    );
    if (!modelRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to load model: {}", MeshletModelErrorToString(modelRes.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_model = std::move(modelRes->model);
    m_modelStreamer->EnqueueInitialAcquires(std::move(modelRes->receipt), std::move(modelRes->imageReceipt));

    if (m_context->GetGpuInfo().rayTracing.rayQuerySupported) {
        auto asRes = AccelerationStructureManager::Create(*m_context);
        if (!asRes.has_value()) {
            VPX_LOG_FATAL(Render, "Failed to create AccelerationStructureManager: {}",
                          AsManagerErrorToString(asRes.error()));
            return std::unexpected(RendererError::InitializationFailed);
        }
        m_asManager = std::move(asRes.value());
        m_asManager->RequestBlasBuild();
    }

    m_camera.LookAt(m_model->GetInitialCameraPosition(), m_model->GetBoundingCenter());

    const std::filesystem::path shaderDir(VPX_SHADER_DIR);
    auto cullerRes = MeshletCuller::Create(*m_context, {
        .cullShaderPath = shaderDir / "meshlet_cull.comp.spv",
        .finalizeShaderPath = shaderDir / "meshlet_cull_finalize.comp.spv",
        .bindlessSetLayout = m_bindlessHeap->GetLayout(),
        .initialCapacity = std::max(65536u, m_model->GetTotalMeshlets()),
        .debugName = "MainMeshletCuller"
    });
    if (!cullerRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create MeshletCuller: {}", MeshletCullerErrorToString(cullerRes.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_culler = std::move(cullerRes.value());

    if (!info.initialHdriPath.empty()) {
        if (!LoadHdriEnvironment(info.initialHdriPath)) {
            VPX_LOG_WARN(Render, "Continuing with procedural sky fallback after HDRI load failure");
        }
    }
    return {};
}

std::expected<bool, RendererError> Renderer::DrawFrame(
    const core::InputState& input,
    UiRecordCallback uiCallback
) noexcept {
    VPX_PROFILE_ZONE_COLOR("Renderer::DrawFrame", ::vpx::profile_color::k_Renderer);
    UpdateTimings();

    if (!m_window || m_window->IsMinimized() ||
        m_window->GetFramebufferWidth() == 0 || m_window->GetFramebufferHeight() == 0) {
        return false;
    }

    const uint32_t fbWidth = m_window->GetFramebufferWidth();
    const uint32_t fbHeight = m_window->GetFramebufferHeight();
    const VkExtent2D swapExtent = m_swapchain->GetExtent();
    if (m_resized || fbWidth != swapExtent.width || fbHeight != swapExtent.height) {
        HandleResize(fbWidth, fbHeight);
    }

    if (auto beginRes = m_frameManager->BeginFrame(); !beginRes.has_value()) {
        VPX_LOG_ERROR(Render, "BeginFrame failed: {}", rhi::FrameErrorToString(beginRes.error()));
        return std::unexpected(RendererError::FrameBeginFailed);
    }

    const uint32_t currentFrameIndex = m_frameManager->GetCurrentFrameIndex();
    uint64_t completedTimeline = 0;
    VkResult semRes = vkGetSemaphoreCounterValue(
        m_context->GetDevice(), m_frameManager->GetTimelineSemaphore(), &completedTimeline
    );
    VPX_VK_CHECK(semRes, "vkGetSemaphoreCounterValue (Deferred GC)");
    if (semRes == VK_SUCCESS) {
        m_modelStreamer->ReleaseRetiredModels(completedTimeline);
        if (m_asManager) {
            m_asManager->CollectGarbage(completedTimeline);
        }
        if (m_bindlessHeap) {
            m_bindlessHeap->CollectGarbage(completedTimeline);
        }
    }

    if (m_modelStreamer->PollCompletedSwap(m_frameManager->GetCurrentTimelineValue(), m_model)) {
        m_camera.LookAt(m_model->GetInitialCameraPosition(), m_model->GetBoundingCenter());
        m_hizHistory.ResetForNewScene();
        if (m_restirDiPass) {
            m_restirDiPass->InvalidateHistory();
        }
        if (m_rtgiPass) {
            m_rtgiPass->RequestHashGridReset();
        }
        m_accumFrameCount = 0u;
        if (m_asManager) {
            m_asManager->RequestBlasBuild();
        }
        if (m_culler) {
            m_culler->GetSettings().freezeView = false;
        }
    }

    if (!m_culler->GetSettings().freezeView || !m_hizHistory.HasValidCullData()) {
        m_culler->ReadbackTelemetry(currentFrameIndex);
    }

    m_camera.Update(input, m_frameTimeMs * 0.001f);

    if (auto capRes = m_culler->EnsureCapacity(m_model->GetTotalMeshlets()); !capRes.has_value()) {
        VPX_LOG_ERROR(Render, "MeshletCuller::EnsureCapacity failed: {}", MeshletCullerErrorToString(capRes.error()));
        return std::unexpected(RendererError::FrameBeginFailed);
    }

    auto& currentFrame = m_frameManager->GetCurrentFrame();
    VkCommandBuffer cmd = currentFrame.mainCommandBuffer;

    uint32_t imageIndex = 0;
    VkResult acquireRes = m_swapchain->AcquireNextImage(currentFrame.imageAvailableSemaphore, &imageIndex);
    if (acquireRes == VK_ERROR_OUT_OF_DATE_KHR) {
        HandleResize(m_window->GetFramebufferWidth(), m_window->GetFramebufferHeight());
        return false;
    }
    if (acquireRes != VK_SUCCESS && acquireRes != VK_SUBOPTIMAL_KHR) {
        VPX_LOG_ERROR(Render, "Failed to acquire swapchain image");
        return std::unexpected(RendererError::SwapchainCreationFailed);
    }

    m_modelStreamer->RecordPendingAcquireBarriers(cmd);

    if (m_asManager && m_model) {
        m_asManager->RecordBuildsAndCompaction(
            cmd,
            currentFrameIndex,
            m_frameManager->GetCurrentTimelineValue() + 1u,
            completedTimeline,
            *m_model,
            glm::mat4(1.0f),
            m_tracyGpuCtx
        );
    }

    const bool hizAvailable = (m_hizPass != nullptr && m_targets != nullptr && m_targets->IsHiZBindlessValid());
    const FrameHiZDecision hizDecision = m_hizHistory.EvaluateFrame(m_culler->GetSettings().freezeView, hizAvailable);
    const uint32_t cullingFlags = m_culler->UpdateCullingParams(currentFrameIndex, m_camera);

    const size_t frameSlotOffset = static_cast<size_t>(currentFrameIndex) * k_FrameUniformsSlotStride;
    const VkDeviceAddress frameUniformsAddr = m_frameUniformsBuffer->GetDeviceAddress() + frameSlotOffset;
    uint32_t rtFlags = 0u;
    if (m_shadowRayPass && m_enableRtShadows) {
        rtFlags |= k_RtFlagEnableShadows;
        if (m_sunDiskAngleDeg > 0.0f) {
            rtFlags |= k_RtFlagEnableSoftSun;
        }
        if (m_enableTerminatorFix) {
            rtFlags |= k_RtFlagEnableTerminatorFix;
        }
        if (m_debugMode == 15u) {
            rtFlags |= k_RtFlagDebugMaskHeatmap;
        }
    }
    const bool hasHdriLights = (m_hdriEnv.satRectsBuffer != nullptr && m_hdriEnv.cubemapHandle.IsValid());
    if (m_restirDiPass && m_enableRestirDi) {
        rtFlags |= k_RtFlagEnableRestirDi;
        if (hasHdriLights) {
            rtFlags |= k_RtFlagEnableHdriLights;
        }
    }
    if (m_rtgiPass && m_enableRtgi) {
        rtFlags |= k_RtFlagEnableRtgi;
        if (m_enableHashGrid) {
            rtFlags |= k_RtFlagEnableHashGrid;
        }
    }

    // Update still-camera progressive accumulation sample counter
    if (m_enableProgressiveAccum && m_debugMode == 0u) {
        const glm::mat4 currVp = m_camera.GetViewProjectionMatrix();
        bool cameraMoved = (m_accumFrameCount == 0u);
        if (!cameraMoved) {
            for (int c = 0; c < 4 && !cameraMoved; ++c) {
                for (int r = 0; r < 4; ++r) {
                    if (std::abs(currVp[c][r] - m_lastAccumViewProj[c][r]) > 1e-6f) {
                        cameraMoved = true;
                        break;
                    }
                }
            }
        }
        m_accumFrameCount = cameraMoved ? 1u : (m_accumFrameCount + 1u);
        m_lastAccumViewProj = currVp;
    } else {
        m_accumFrameCount = 0u;
    }

    const GpuFrameUniforms frameUniforms = m_hizHistory.BuildFrameUniforms(FrameUniformsBuildInfo{
        .camera = &m_camera,
        .model = m_model.get(),
        .culler = m_culler.get(),
        .hizPyramid = m_targets ? m_targets->GetHiZPyramid() : nullptr,
        .frameIndex = currentFrameIndex,
        .rtFrameCounter = m_frameCounter++,
        .rtFlags = rtFlags,
        .sunIntensity = m_sunIntensity,
        .sunAngularRadiusRad = glm::radians(m_sunDiskAngleDeg),
        .dfgLutTexIdx = m_dfgLut.handle.IsValid() ? m_dfgLut.handle.GetIndex() : 0u,
        .envCubemapIdx = m_hdriEnv.GetEncodedCubemapIndex(),
        .hdriSatRectsAddr = m_hdriEnv.satRectsBuffer ? m_hdriEnv.satRectsBuffer->GetDeviceAddress() : 0u,
        .hdriSplitTreeAddr = m_hdriEnv.splitTreeBuffer ? m_hdriEnv.splitTreeBuffer->GetDeviceAddress() : 0u,
        .hashGridAccumAddr = m_rtgiPass ? m_rtgiPass->GetHashGridAccumAddress() : 0u,
        .hashGridResolvedAddr = m_rtgiPass ? m_rtgiPass->GetHashGridResolvedAddress() : 0u,
        .hashGridMinCellSize = m_model ? std::clamp(m_model->GetBoundingRadius() * 0.005f, 0.002f, 0.1f) : 0.05f,
        .debugMode = m_debugMode,
        .toneMapMode = m_toneMapMode,
        .exposureEV = m_exposureEV,
        .totalTime = m_totalTime
    }, hizDecision);
    m_frameUniformsBuffer->UploadValue(frameUniforms, frameSlotOffset);

    // Barrier: GpuFrameUniforms ring slot, HOST_WRITE -> COMPUTE/MESH/FRAGMENT shader storage reads
    rhi::CmdBufferBarrier(
        cmd,
        m_frameUniformsBuffer->GetHandle(),
        VK_PIPELINE_STAGE_2_HOST_BIT,
        VK_ACCESS_2_HOST_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
        frameSlotOffset,
        sizeof(GpuFrameUniforms)
    );

    if (hizDecision.runCulling) {
        m_culler->RecordPhase1Cull(
            cmd,
            currentFrameIndex,
            m_bindlessHeap ? m_bindlessHeap->GetDescriptorSet() : VK_NULL_HANDLE,
            frameUniformsAddr,
            m_model->GetTotalMeshlets(),
            cullingFlags,
            m_tracyGpuCtx
        );
    }

    const MeshletPushConstants pushConstants{
        .frameUniformsAddr = frameUniformsAddr,
        .cullCountersAddr = m_culler->GetCullCountersAddress(),
        .counterSlot = 0u,
        .isMaskPass = 0u,
        .isPhase2 = 0u
    };

    RecordRenderPasses(cmd, currentFrameIndex, imageIndex, pushConstants, frameUniformsAddr, cullingFlags, hizDecision, uiCallback);

    VkSemaphore renderFinishedSemaphore = m_swapchain->GetRenderFinishedSemaphore(imageIndex);
    if (m_frameManager->SubmitFrame(m_context->GetGraphicsQueue(), renderFinishedSemaphore) != VK_SUCCESS) {
        VPX_LOG_ERROR(Render, "Failed to submit frame to graphics queue");
        return std::unexpected(RendererError::SubmitFailed);
    }

    m_hizHistory.CommitFrame(hizDecision, m_camera);

    VkResult presentRes = m_swapchain->QueuePresent(m_context->GetPresentQueue(), imageIndex);
    if (presentRes == VK_ERROR_OUT_OF_DATE_KHR || presentRes == VK_SUBOPTIMAL_KHR) {
        HandleResize(m_window->GetFramebufferWidth(), m_window->GetFramebufferHeight());
    } else if (presentRes != VK_SUCCESS) {
        VPX_VK_CHECK(presentRes, "Swapchain::QueuePresent");
        return std::unexpected(RendererError::SubmitFailed);
    }

    VPX_PROFILE_FRAME_END();
    return true;
}

void Renderer::RequestModelLoadAsync(const std::filesystem::path& gltfPath) noexcept {
    if (m_modelStreamer) {
        m_modelStreamer->RequestLoadAsync(gltfPath);
    }
}

bool Renderer::LoadHdriEnvironment(const std::filesystem::path& hdriPath) noexcept {
    if (!m_context || !m_bindlessHeap) {
        VPX_LOG_ERROR(Render, "Renderer::LoadHdriEnvironment called before RHI initialization");
        return false;
    }

    auto hdriDataRes = assets::LoadHdriFromFile(hdriPath);
    if (!hdriDataRes.has_value()) {
        VPX_LOG_ERROR(Render, "Failed to load HDRI '{}': {}",
                      hdriPath.string(), assets::HdriLoadErrorToString(hdriDataRes.error()));
        return false;
    }

    const std::filesystem::path shaderPath = std::filesystem::path(VPX_SHADER_DIR) / "equirect_to_cubemap.comp.spv";
    auto envRes = GenerateHdriEnvironment(*m_context, *m_bindlessHeap, hdriDataRes.value(), shaderPath);
    if (!envRes.has_value()) {
        VPX_LOG_ERROR(Render, "Failed to generate HDRI cubemap for '{}': {}",
                      hdriPath.string(), HdriGenErrorToString(envRes.error()));
        return false;
    }

    if (m_hdriEnv.cubemap) {
        VPX_VK_CHECK(vkDeviceWaitIdle(m_context->GetDevice()), "vkDeviceWaitIdle (HDRI swap)");
        if (m_hdriEnv.cubemapHandle.IsValid()) {
            m_bindlessHeap->UnregisterImmediate(m_hdriEnv.cubemapHandle);
        }
    }
    m_hdriEnv = std::move(envRes.value());
    // Default procedural sun off when an HDRI environment is loaded so the HDRI is the sole sky/sun source.
    m_sunIntensity = 0.0f;
    if (m_restirDiPass) {
        m_restirDiPass->InvalidateHistory();
    }
    if (m_rtgiPass) {
        m_rtgiPass->RequestHashGridReset();
    }
    m_accumFrameCount = 0u;
    return true;
}

void Renderer::UpdateTimings() noexcept {
    auto currentTime = std::chrono::high_resolution_clock::now();
    if (m_lastFrameTime.time_since_epoch().count() > 0) {
        m_frameTimeMs = std::chrono::duration<float, std::milli>(currentTime - m_lastFrameTime).count();
        m_fps = 1000.0f / (m_frameTimeMs > 0.0f ? m_frameTimeMs : 1.0f);
    }
    m_lastFrameTime = currentTime;
    m_totalTime += m_frameTimeMs * 0.001f;
}

RendererStats Renderer::GetStats() const noexcept {
    RendererStats stats{};
    stats.frameTimeMs = m_frameTimeMs;
    stats.fps = m_fps;
    if (m_context) {
        const auto& gpuInfo = m_context->GetGpuInfo();
        stats.vramGB = static_cast<double>(gpuInfo.vramBytes) / (1024.0 * 1024.0 * 1024.0);
        stats.gpuName = gpuInfo.name;
        stats.rtSupported = gpuInfo.rayTracing.rayQuerySupported;
    }
    if (m_asManager) {
        stats.blasUncompactedBytes = m_asManager->GetUncompactedBlasBytes();
        stats.blasCompactedBytes = m_asManager->GetCompactedBlasBytes();
        stats.blasCompacted = m_asManager->IsBlasCompacted();
    }
    stats.cameraPosition = m_camera.GetPosition();
    stats.cameraTarget = m_camera.GetTarget();
    stats.totalMeshlets = m_model ? m_model->GetTotalMeshlets() : 0u;
    if (m_culler) {
        const auto& telemetry = m_culler->GetLastTelemetry();
        stats.visibleMeshlets = telemetry.visibleMeshlets;
        stats.frustumCulled = telemetry.frustumCulled;
        stats.coneCulled = telemetry.coneCulled;
        stats.phase1Occluded = telemetry.phase1Occluded;
        stats.phase1Visible = telemetry.phase1Visible;
        stats.phase2Rescued = telemetry.phase2Rescued;
    }
    if (m_targets && m_targets->GetHiZPyramid()) {
        const auto* hiz = m_targets->GetHiZPyramid();
        stats.hizWidth = hiz->GetWidth();
        stats.hizHeight = hiz->GetHeight();
        stats.hizMipCount = hiz->GetMipCount();
    }
    stats.accumSampleCount = m_accumFrameCount;
    stats.historyValid = m_hizHistory.IsHistoryValid();
    return stats;
}

RendererSettings Renderer::GetSettings() const noexcept {
    RendererSettings settings{
        .cameraMoveSpeed = m_camera.GetMoveSpeed(),
        .cameraSensitivity = m_camera.GetSensitivity(),
        .debugMode = m_debugMode,
        .toneMapMode = m_toneMapMode,
        .exposureEV = m_exposureEV,
        .hizMipPreview = m_hizMipPreview,
        .sunIntensity = m_sunIntensity,
        .sunDiskAngleDeg = m_sunDiskAngleDeg,
        .terminatorFixStrength = m_terminatorFixStrength,
        .cameraMode = m_camera.GetMode(),
        .requestCameraReset = false,
        .enableHiZ = m_hizHistory.IsHiZEnabled(),
        .enableTwoPhase = m_hizHistory.IsTwoPhaseEnabled(),
        .enableRtShadows = m_enableRtShadows,
        .enableTerminatorFix = m_enableTerminatorFix,
        .enableRestirDi = m_enableRestirDi,
        .enableRtgi = m_enableRtgi,
        .enableHashGrid = m_enableHashGrid,
        .enableProgressiveAccum = m_enableProgressiveAccum
    };
    if (m_culler) {
        const auto& cullerSettings = m_culler->GetSettings();
        settings.enableFrustum = cullerSettings.enableFrustum;
        settings.enableCone = cullerSettings.enableCone;
        settings.freezeCullingView = cullerSettings.freezeView;
    }
    return settings;
}

void Renderer::ApplySettings(const RendererSettings& settings) noexcept {
    const float clampedSunIntensity = std::clamp(settings.sunIntensity, 0.0f, 10.0f);
    const bool sunIntensityChanged = std::abs(m_sunIntensity - clampedSunIntensity) > 1e-4f;
    const bool rtSettingsChanged =
        (m_debugMode != settings.debugMode) ||
        sunIntensityChanged ||
        (std::abs(m_sunDiskAngleDeg - std::clamp(settings.sunDiskAngleDeg, 0.0f, 3.0f)) > 1e-5f) ||
        (std::abs(m_terminatorFixStrength - std::clamp(settings.terminatorFixStrength, 0.0f, 1.0f)) > 1e-5f) ||
        (m_enableRtShadows != settings.enableRtShadows) ||
        (m_enableTerminatorFix != settings.enableTerminatorFix) ||
        (m_enableRestirDi != settings.enableRestirDi) ||
        (m_enableRtgi != settings.enableRtgi) ||
        (m_enableHashGrid != settings.enableHashGrid) ||
        (m_enableProgressiveAccum != settings.enableProgressiveAccum);

    m_debugMode = settings.debugMode;
    m_toneMapMode = settings.toneMapMode;
    m_exposureEV = settings.exposureEV;
    m_hizMipPreview = settings.hizMipPreview;
    m_sunIntensity = clampedSunIntensity;
    m_sunDiskAngleDeg = std::clamp(settings.sunDiskAngleDeg, 0.0f, 3.0f);
    m_terminatorFixStrength = std::clamp(settings.terminatorFixStrength, 0.0f, 1.0f);
    m_enableRtShadows = settings.enableRtShadows;
    m_enableTerminatorFix = settings.enableTerminatorFix;
    if (m_enableRestirDi != settings.enableRestirDi && m_restirDiPass) {
        m_restirDiPass->InvalidateHistory();
    }
    m_enableRestirDi = settings.enableRestirDi;
    if ((m_enableHashGrid != settings.enableHashGrid || m_enableRtgi != settings.enableRtgi || sunIntensityChanged) && m_rtgiPass) {
        m_rtgiPass->RequestHashGridReset();
    }
    m_enableRtgi = settings.enableRtgi;
    m_enableHashGrid = settings.enableHashGrid;
    m_enableProgressiveAccum = settings.enableProgressiveAccum;
    if (rtSettingsChanged) {
        m_accumFrameCount = 0u;
    }

    m_hizHistory.SetHiZEnabled(settings.enableHiZ);
    m_hizHistory.SetTwoPhaseEnabled(settings.enableTwoPhase);

    if (m_culler) {
        auto& cullerSettings = m_culler->GetSettings();
        cullerSettings.enableFrustum = settings.enableFrustum;
        cullerSettings.enableCone = settings.enableCone;
        cullerSettings.freezeView = settings.freezeCullingView;
    }

    if (settings.cameraMode != m_camera.GetMode()) {
        m_camera.SetMode(settings.cameraMode);
    }
    m_camera.SetMoveSpeed(settings.cameraMoveSpeed);
    m_camera.SetSensitivity(settings.cameraSensitivity);

    if (settings.requestCameraReset) {
        m_camera.LookAt(glm::vec3(0.0f, 1.5f, 3.5f), glm::vec3(0.0f, 0.0f, 0.0f));
        if (m_restirDiPass) {
            m_restirDiPass->InvalidateHistory();
        }
        if (m_rtgiPass) {
            m_rtgiPass->RequestHashGridReset();
        }
        m_accumFrameCount = 0u;
        m_hizHistory.InvalidateHistory();
    }
}

void Renderer::RecordRenderPasses(
    VkCommandBuffer cmd,
    uint32_t frameIndex,
    uint32_t imageIndex,
    const MeshletPushConstants& pushConstants,
    VkDeviceAddress frameUniformsAddr,
    uint32_t cullingFlags,
    const FrameHiZDecision& hizDecision,
    UiRecordCallback uiCallback
) noexcept {
    VPX_PROFILE_ZONE_COLOR("Renderer::RecordRenderPasses", ::vpx::profile_color::k_Renderer);
    const auto& swapchainImages = m_swapchain->GetImages();
    VkImage colorImage = swapchainImages[imageIndex].image;
    VkImageView colorView = swapchainImages[imageIndex].view;
    VkExtent2D extent = m_swapchain->GetExtent();
    VkDescriptorSet bindlessSet = m_bindlessHeap ? m_bindlessHeap->GetDescriptorSet() : VK_NULL_HANDLE;
    HiZPyramid* hizPyramid = m_targets->GetHiZPyramid();

    // 1. Phase 1 Visibility Pass (LOAD_OP_CLEAR, Slots 0/1)
    m_visibilityPass->Execute(cmd, VisibilityPassParams{
        .visibilityBuffer = m_targets->GetVisibilityBuffer(),
        .depthImage = m_swapchain->GetDepthImage(),
        .depthImageView = m_swapchain->GetDepthImageView(),
        .screenExtent = extent,
        .bindlessDescriptorSet = bindlessSet,
        .pushConstants = pushConstants,
        .opaqueMeshletCount = m_model->GetOpaqueMeshletCount(),
        .maskMeshletCount = m_model->GetMaskMeshletCount(),
        .gpuProfileCtx = m_tracyGpuCtx,
        .indirectBuffer = m_culler->GetIndirectCommandBuffer(),
        .opaqueIndirectOffset = MeshletCuller::GetIndirectOffset(0u),
        .maskIndirectOffset = MeshletCuller::GetIndirectOffset(1u),
        .phase = VisibilityPassPhase::Phase1Clear
    });

    // 1b. Two-Phase Occlusion Rescue: Mid-Frame Hi-Z -> Phase 2 Cull -> Phase 2 Visibility (LOAD_OP_LOAD, Slots 2/3)
    if (hizDecision.runTwoPhase) {
        if (hizDecision.runCulling && m_hizPass && hizPyramid) {
            m_hizPass->Execute(cmd, HiZPassParams{
                .depthImage = m_swapchain->GetDepthImage(),
                .depthImageView = m_swapchain->GetDepthImageView(),
                .depthExtent = extent,
                .hizPyramid = *hizPyramid,
                .gpuProfileCtx = m_tracyGpuCtx,
                .transitionDepthToReadOnly = true
            });

            m_culler->RecordPhase2Cull(cmd, frameIndex, bindlessSet, frameUniformsAddr, cullingFlags, m_tracyGpuCtx);
        }

        m_visibilityPass->Execute(cmd, VisibilityPassParams{
            .visibilityBuffer = m_targets->GetVisibilityBuffer(),
            .depthImage = m_swapchain->GetDepthImage(),
            .depthImageView = m_swapchain->GetDepthImageView(),
            .screenExtent = extent,
            .bindlessDescriptorSet = bindlessSet,
            .pushConstants = pushConstants,
            .opaqueMeshletCount = m_model->GetOpaqueMeshletCount(),
            .maskMeshletCount = m_model->GetMaskMeshletCount(),
            .gpuProfileCtx = m_tracyGpuCtx,
            .indirectBuffer = m_culler->GetIndirectCommandBuffer(),
            .opaqueIndirectOffset = MeshletCuller::GetIndirectOffset(2u),
            .maskIndirectOffset = MeshletCuller::GetIndirectOffset(3u),
            .phase = VisibilityPassPhase::Phase2Load,
            .depthWasReadByCompute = hizDecision.runCulling
        });
    }

    if (hizDecision.runCulling) {
        m_culler->RecordTelemetryCopy(cmd, frameIndex);
    }

    // 1c. End-of-Frame Hi-Z Pyramid Build (builds next frame's prevHiZ from final Depth)
    if (hizDecision.buildEndOfFrameHiZ && m_hizPass && hizPyramid) {
        m_hizPass->Execute(cmd, HiZPassParams{
            .depthImage = m_swapchain->GetDepthImage(),
            .depthImageView = m_swapchain->GetDepthImageView(),
            .depthExtent = extent,
            .hizPyramid = *hizPyramid,
            .gpuProfileCtx = m_tracyGpuCtx,
            .transitionDepthToReadOnly = true
        });
    }

    // 1d. Inline Ray-Traced Sun Shadows (skipped when procedural sun intensity == 0.0)
    ShadowMaskBuffer* shadowMask = m_targets ? m_targets->GetShadowMask() : nullptr;
    const bool ranShadowPass = m_enableRtShadows &&
                               (m_sunIntensity > 0.0f) &&
                               (m_shadowRayPass != nullptr) &&
                               (shadowMask != nullptr &&
                                shadowMask->GetImage() != VK_NULL_HANDLE &&
                                shadowMask->GetImageView() != VK_NULL_HANDLE) &&
                               (m_asManager != nullptr && m_asManager->HasValidTlas());
    if (ranShadowPass) {
        m_shadowRayPass->Execute(cmd, ShadowRayPassParams{
            .visibilityBuffer = m_targets->GetVisibilityBuffer(),
            .shadowMask = *shadowMask,
            .tlas = m_asManager->GetTlasHandle(),
            .bindlessDescriptorSet = bindlessSet,
            .frameUniformsAddress = frameUniformsAddr,
            .screenExtent = extent,
            .terminatorStrength = m_terminatorFixStrength,
            .gpuProfileCtx = m_tracyGpuCtx
        });
    }

    // 1e. Emissive + HDRI Many-Light ReSTIR DI (zero-cost skip when scene has no emissive tris and no HDRI)
    const uint32_t currentRtFrame = (m_frameCounter > 0u) ? (m_frameCounter - 1u) : 0u;
    const bool hasRestirLights = (m_model && m_model->GetEmissiveTriangleCount() > 0u) ||
                                 (m_hdriEnv.satRectsBuffer != nullptr && m_hdriEnv.cubemapHandle.IsValid());
    const bool ranRestirDi = m_enableRestirDi &&
                             hasRestirLights &&
                             (m_restirDiPass != nullptr &&
                              m_restirDiPass->GetWidth() == extent.width &&
                              m_restirDiPass->GetHeight() == extent.height) &&
                             (m_asManager != nullptr && m_asManager->HasValidTlas());
    if (ranRestirDi) {
        m_restirDiPass->Execute(cmd, RestirDiExecuteParams{
            .visibilityBuffer = m_targets->GetVisibilityBuffer(),
            .tlas = m_asManager->GetTlasHandle(),
            .bindlessDescriptorSet = bindlessSet,
            .frameUniformsAddress = frameUniformsAddr,
            .screenExtent = extent,
            .frameCounter = currentRtFrame,
            .visBufferAlreadyShaderRead = ranShadowPass,
            .gpuProfileCtx = m_tracyGpuCtx
        });
    }

    // 1f. 1-Bounce RTGI (Spherical-Cap VNDF) + 32 MiB SHaRC Spatial Hash Grid
    const bool ranRtgi = m_enableRtgi &&
                         (m_rtgiPass != nullptr &&
                          m_rtgiPass->GetWidth() == extent.width &&
                          m_rtgiPass->GetHeight() == extent.height) &&
                         (m_asManager != nullptr && m_asManager->HasValidTlas());
    if (ranRtgi) {
        m_rtgiPass->Execute(cmd, RtgiExecuteParams{
            .visibilityBuffer = m_targets->GetVisibilityBuffer(),
            .tlas = m_asManager->GetTlasHandle(),
            .bindlessDescriptorSet = bindlessSet,
            .frameUniformsAddress = frameUniformsAddr,
            .screenExtent = extent,
            .frameCounter = currentRtFrame,
            .enableHashGrid = m_enableHashGrid,
            .visBufferAlreadyShaderRead = ranShadowPass || ranRestirDi,
            .gpuProfileCtx = m_tracyGpuCtx
        });
    }

    // 2. Resolve Pass (exposes hizTexIdx only when HiZPyramid is in SHADER_READ_ONLY_OPTIMAL)
    const bool hizReadyForPreview = (hizPyramid != nullptr) && (m_hizHistory.IsHistoryValid() || hizDecision.buildEndOfFrameHiZ);
    m_resolvePass->Execute(cmd, ResolvePassParams{
        .visibilityBuffer = m_targets->GetVisibilityBuffer(),
        .hdrColorBuffer = m_targets->GetHdrColorBuffer(),
        .bindlessDescriptorSet = bindlessSet,
        .frameUniformsAddress = frameUniformsAddr,
        .screenExtent = extent,
        .hizTexIdx = hizReadyForPreview ? hizPyramid->GetBindlessIndex() : 0u,
        .hizMipPreview = m_hizMipPreview,
        .hizExtent = hizReadyForPreview ? hizPyramid->GetExtent() : VkExtent2D{ 0, 0 },
        .shadowMaskTexIdx = ranShadowPass ? m_targets->GetShadowMaskTexIdx() : 0u,
        .restirDiTexIdx = ranRestirDi ? m_restirDiPass->GetDirectRadianceTexIdx() : 0u,
        .restirDupTexIdx = ranRestirDi ? m_restirDiPass->GetDuplicationMapTexIdx() : 0u,
        .diffuseGiTexIdx = ranRtgi ? m_rtgiPass->GetRawDiffuseGiTexIdx() : 0u,
        .specularGiTexIdx = ranRtgi ? m_rtgiPass->GetRawSpecularGiTexIdx() : 0u,
        .guideNormalDepthTexIdx = ranRtgi ? m_rtgiPass->GetGuideNormalDepthTexIdx() : 0u,
        .accumImage = m_accumHdrImage ? m_accumHdrImage->GetHandle() : VK_NULL_HANDLE,
        .accumImageView = m_accumHdrImage ? m_accumHdrImage->GetView() : VK_NULL_HANDLE,
        .accumFrameCount = m_accumFrameCount,
        .visBufferAlreadyShaderRead = ranShadowPass || ranRestirDi || ranRtgi,
        .gpuProfileCtx = m_tracyGpuCtx
    });

    // 3. ToneMap Pass (Mesh Shader Fullscreen Triangle -> Swapchain COLOR_ATTACHMENT_OPTIMAL)
    m_toneMapPass->Execute(cmd, ToneMapPassParams{
        .srcHdrColor = m_targets->GetHdrColorBuffer(),
        .dstSwapchainImage = colorImage,
        .dstSwapchainImageView = colorView,
        .dstExtent = extent,
        .exposureEV = m_exposureEV,
        .toneMapMode = m_toneMapMode,
        .gpuProfileCtx = m_tracyGpuCtx
    });

    // 4. UI Pass
    m_uiPass->Execute(cmd, UiPassParams{
        .dstSwapchainImage = colorImage,
        .dstSwapchainImageView = colorView,
        .screenExtent = extent,
        .enabled = uiCallback.IsValid(),
        .recordUi = uiCallback,
        .gpuProfileCtx = m_tracyGpuCtx
    });

    VPX_GPU_PROFILE_COLLECT(m_tracyGpuCtx, cmd);
}

void Renderer::HandleResize(uint32_t width, uint32_t height) noexcept {
    VPX_PROFILE_ZONE_COLOR("Renderer::HandleResize", ::vpx::profile_color::k_Renderer);
    if (width == 0 || height == 0) return;

    if (m_context && m_context->GetDevice() != VK_NULL_HANDLE) {
        VPX_VK_CHECK(vkDeviceWaitIdle(m_context->GetDevice()), "vkDeviceWaitIdle (Renderer::HandleResize)");
    }

    if (auto res = m_swapchain->Recreate(width, height); !res) {
        VPX_LOG_ERROR(Render, "Swapchain recreation failed ({}x{}): {}", width, height,
                      rhi::SwapchainErrorToString(res.error()));
        return;
    }
    const VkExtent2D newExtent = m_swapchain->GetExtent();

    bool targetsResized = true;
    if (m_targets) {
        if (auto res = m_targets->Resize(newExtent.width, newExtent.height); !res) {
            targetsResized = false;
            if (res.error() == ViewportTargetsError::HiZPyramidFailed) {
                m_hizMipPreview = -1;
            }
        } else if (auto* hiz = m_targets->GetHiZPyramid();
                   hiz && m_hizMipPreview >= static_cast<int32_t>(hiz->GetMipCount())) {
            m_hizMipPreview = static_cast<int32_t>(hiz->GetMipCount()) - 1;
        }
    }

    if (m_restirDiPass) {
        if (auto res = m_restirDiPass->Resize(newExtent.width, newExtent.height); !res) {
            VPX_LOG_ERROR(Render, "RestirDiPass::Resize failed: {}", RestirDiErrorToString(res.error()));
            targetsResized = false;
        }
    }
    if (m_rtgiPass) {
        if (auto res = m_rtgiPass->Resize(newExtent.width, newExtent.height); !res) {
            VPX_LOG_ERROR(Render, "RtgiPass::Resize failed: {}", RtgiErrorToString(res.error()));
            targetsResized = false;
        }
    }
    if (m_context) {
        m_accumHdrImage.reset();
        auto accumRes = rhi::Image::Create({
            .context = m_context.get(),
            .width = newExtent.width,
            .height = newExtent.height,
            .mipLevels = 1u,
            .format = VK_FORMAT_R32G32B32A32_SFLOAT,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT,
            .debugName = "ProgressiveAccum_RGBA32F"
        });
        if (accumRes.has_value()) {
            m_accumHdrImage = std::move(accumRes.value());
        } else {
            VPX_LOG_ERROR(Render, "Failed to resize Progressive Accumulation image");
            targetsResized = false;
        }
    }
    m_accumFrameCount = 0u;

    m_hizHistory.InvalidateHistory();
    m_camera.SetAspect(static_cast<float>(newExtent.width) / static_cast<float>(newExtent.height));
    m_resized = !targetsResized;
}

void Renderer::OnResize(uint32_t width, uint32_t height) noexcept {
    m_resized = true;
    if (width > 0 && height > 0) {
        m_camera.SetAspect(static_cast<float>(width) / static_cast<float>(height));
    }
}

} // End of namespace vpx::renderer
