#include "renderer.h"
#include "core/profiler.h"
#include "core/threading/job_system.h"
#include "rhi/vulkan/tracy_gpu.h"
#include "core/logging.h"
#include "rhi/vulkan/vk_check.h"

#include <condition_variable>
#include <mutex>
#include <optional>
#include <utility>

namespace vpx::renderer {

struct Renderer::AsyncLoadState {
    struct PendingModelSwap {
        std::unique_ptr<MeshletModel> model;
        rhi::TransferReceipt receipt;
        rhi::ImageTransferReceipt imageReceipt;
    };

    std::mutex mutex;
    std::condition_variable cv;
    uint32_t inFlight = 0;
    std::optional<PendingModelSwap> pendingSwap;
};

std::string_view RendererErrorToString(RendererError error) noexcept {
    switch (error) {
        case RendererError::InvalidWindow: return "Invalid Window Pointer Provided";
        case RendererError::InitializationFailed: return "Renderer Initialization Failed";
        case RendererError::ContextCreationFailed: return "Vulkan Context Creation Failed";
        case RendererError::SwapchainCreationFailed: return "Vulkan Swapchain Creation Failed";
        case RendererError::FrameManagerCreationFailed: return "FrameManager Creation Failed";
        case RendererError::PipelineCreationFailed: return "Pipeline Creation Failed";
        case RendererError::UiCreationFailed: return "ImGuiLayer Creation Failed";
        case RendererError::FrameBeginFailed: return "Frame Begin Failed";
        case RendererError::SubmitFailed: return "Queue Submit Failed";
    }
    return "Unknown Renderer Error";
}

Renderer::Renderer(PrivateToken) noexcept {}
Renderer::~Renderer() { Shutdown(); }

Renderer::Renderer(Renderer&& other) noexcept
    : m_camera(other.m_camera)
    , m_window(other.m_window)
    , m_jobSystem(other.m_jobSystem)
    , m_context(std::move(other.m_context))
    , m_swapchain(std::move(other.m_swapchain))
    , m_frameManager(std::move(other.m_frameManager))
    , m_transferManager(std::move(other.m_transferManager))
    , m_bindlessHeap(std::move(other.m_bindlessHeap))
    , m_frameUniformsBuffer(std::move(other.m_frameUniformsBuffer))
    , m_visibilityPass(std::move(other.m_visibilityPass))
    , m_hizPass(std::move(other.m_hizPass))
    , m_resolvePass(std::move(other.m_resolvePass))
    , m_toneMapPass(std::move(other.m_toneMapPass))
    , m_uiPass(std::move(other.m_uiPass))
    , m_imguiLayer(std::move(other.m_imguiLayer))
    , m_tracyGpuCtx(other.m_tracyGpuCtx)
    , m_dfgLut(std::move(other.m_dfgLut))
    , m_model(std::move(other.m_model))
    , m_retiredModels(std::move(other.m_retiredModels))
    , m_pendingAcquireBuffers(std::move(other.m_pendingAcquireBuffers))
    , m_pendingAcquireImages(std::move(other.m_pendingAcquireImages))
    , m_asyncState(std::move(other.m_asyncState))
    , m_culler(std::move(other.m_culler))
    , m_visibilityBuffer(std::move(other.m_visibilityBuffer))
    , m_hdrSceneColor(std::move(other.m_hdrSceneColor))
    , m_hizPyramid(std::move(other.m_hizPyramid))
    , m_debugMode(other.m_debugMode)
    , m_toneMapMode(other.m_toneMapMode)
    , m_exposureEV(other.m_exposureEV)
    , m_hizMipPreview(other.m_hizMipPreview)
    , m_prevView(other.m_prevView)
    , m_prevViewProj(other.m_prevViewProj)
    , m_prevProjParams(other.m_prevProjParams)
    , m_historyValid(std::exchange(other.m_historyValid, false))
    , m_enableHiZ(other.m_enableHiZ)
    , m_enableTwoPhase(other.m_enableTwoPhase)
    , m_hasValidCullData(std::exchange(other.m_hasValidCullData, false))
    , m_frozenHadPhase2(std::exchange(other.m_frozenHadPhase2, false))
    , m_clearColor(other.m_clearColor)
    , m_resized(other.m_resized)
    , m_lastFrameTime(other.m_lastFrameTime)
    , m_frameTimeMs(other.m_frameTimeMs)
    , m_fps(other.m_fps)
    , m_totalTime(other.m_totalTime) {

    other.m_window = nullptr;
    other.m_jobSystem = nullptr;
    other.m_tracyGpuCtx = nullptr;
    other.m_resized = false;
    other.m_totalTime = 0.0f;
}

Renderer& Renderer::operator=(Renderer&& other) noexcept {
    if (this != &other) {
        Shutdown(); // Clean up current resources before taking ownership

        m_camera = other.m_camera;
        m_window = other.m_window;
        m_jobSystem = other.m_jobSystem;
        m_context = std::move(other.m_context);
        m_swapchain = std::move(other.m_swapchain);
        m_frameManager = std::move(other.m_frameManager);
        m_transferManager = std::move(other.m_transferManager);
        m_bindlessHeap = std::move(other.m_bindlessHeap);
        m_frameUniformsBuffer = std::move(other.m_frameUniformsBuffer);
        m_visibilityPass = std::move(other.m_visibilityPass);
        m_hizPass = std::move(other.m_hizPass);
        m_resolvePass = std::move(other.m_resolvePass);
        m_toneMapPass = std::move(other.m_toneMapPass);
        m_uiPass = std::move(other.m_uiPass);
        m_imguiLayer = std::move(other.m_imguiLayer);
        m_tracyGpuCtx = other.m_tracyGpuCtx;
        m_dfgLut = std::move(other.m_dfgLut);

        m_model = std::move(other.m_model);
        m_retiredModels = std::move(other.m_retiredModels);
        m_pendingAcquireBuffers = std::move(other.m_pendingAcquireBuffers);
        m_pendingAcquireImages = std::move(other.m_pendingAcquireImages);
        m_asyncState = std::move(other.m_asyncState);
        m_culler = std::move(other.m_culler);
        m_visibilityBuffer = std::move(other.m_visibilityBuffer);
        m_hdrSceneColor = std::move(other.m_hdrSceneColor);
        m_hizPyramid = std::move(other.m_hizPyramid);
        m_debugMode = other.m_debugMode;
        m_toneMapMode = other.m_toneMapMode;
        m_exposureEV = other.m_exposureEV;
        m_hizMipPreview = other.m_hizMipPreview;
        m_prevView = other.m_prevView;
        m_prevViewProj = other.m_prevViewProj;
        m_prevProjParams = other.m_prevProjParams;
        m_historyValid = std::exchange(other.m_historyValid, false);
        m_enableHiZ = other.m_enableHiZ;
        m_enableTwoPhase = other.m_enableTwoPhase;
        m_hasValidCullData = std::exchange(other.m_hasValidCullData, false);
        m_frozenHadPhase2 = std::exchange(other.m_frozenHadPhase2, false);

        m_clearColor = other.m_clearColor;
        m_resized = other.m_resized;
        m_lastFrameTime = other.m_lastFrameTime;
        m_frameTimeMs = other.m_frameTimeMs;
        m_fps = other.m_fps;
        m_totalTime = other.m_totalTime;

        other.m_window = nullptr;
        other.m_jobSystem = nullptr;
        other.m_tracyGpuCtx = nullptr;
        other.m_resized = false;
        other.m_totalTime = 0.0f;
    }
    return *this;
}

void Renderer::Shutdown() noexcept {
    if (!m_context && !m_window && !m_transferManager) return;

    // 0. Drain any in-flight async I/O model loads BEFORE waiting on GPU or destroying Vulkan handles
    if (m_asyncState) {
        std::unique_lock<std::mutex> lock(m_asyncState->mutex);
        m_asyncState->cv.wait(lock, [this] { return m_asyncState->inFlight == 0; });
    }

    // 1. Wait for GPU to finish all in-flight rendering work first
    if (m_context && m_context->GetDevice() != VK_NULL_HANDLE) {
        VPX_VK_CHECK(vkDeviceWaitIdle(m_context->GetDevice()), "vkDeviceWaitIdle (Renderer::Shutdown)");
    }

    // 2. Destroy Tracy GPU Profiler Context (frees Vulkan query pools)
    if (m_tracyGpuCtx != nullptr) {
        rhi::DestroyGpuProfilerContext(m_tracyGpuCtx);
        m_tracyGpuCtx = nullptr;
    }

    // 3. Destroy all GPU Meshlet BDA Buffers (Must happen while VMA allocator is alive and GPU is idle)
    m_culler.reset();
    m_model.reset();
    if (m_asyncState) {
        m_asyncState->pendingSwap.reset();
    }
    for (auto& retired : m_retiredModels) {
        retired.reset();
    }
    m_pendingAcquireBuffers.clear();
    m_pendingAcquireImages.clear();
    m_dfgLut.image.reset();
    m_dfgLut.handle = {};
    m_frameUniformsBuffer.reset();
    m_hizPass.reset();
    m_hizPyramid.reset();
    m_bindlessHeap.reset();
    m_visibilityBuffer.reset();
    m_hdrSceneColor.reset();

    // 4. Destroy Graphics & Compute Pipelines (frees VkPipeline and VkPipelineLayout)
    m_visibilityPass.reset();
    m_resolvePass.reset();
    m_toneMapPass.reset();
    m_uiPass.reset();

    // 5. Destroy ImGui UI Layer (frees ImGui descriptor pool and fonts)
    m_imguiLayer.reset();

    // 6. Destroy Frame Manager & Transfer Manager (frees timeline semaphores, command pools, staging ring)
    m_frameManager.reset();
    m_transferManager.reset();

    // 7. Destroy Swapchain (frees swapchain images, image views, and depth buffers)
    m_swapchain.reset();

    // 8. Destroy Context (frees VMA Allocator, VkDevice, Queues, and VkInstance)
    m_context.reset();
    m_asyncState.reset();
    m_resized = false;
    m_historyValid = false;
    m_hasValidCullData = false;
    m_frozenHadPhase2 = false;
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
    auto result = renderer->InitInternal(info);
    if (!result.has_value()) {
        return std::unexpected(result.error());
    }

    return renderer;
}

std::expected<void, RendererError> Renderer::InitInternal(const RendererCreateInfo& info) noexcept {
    m_window = info.window;
    m_jobSystem = info.jobSystem;
    m_asyncState = std::make_unique<AsyncLoadState>();

    // Initialize Camera Aspect Ratio from Window
    if (m_window) {
        float aspect = static_cast<float>(m_window->GetWidth()) / static_cast<float>(m_window->GetHeight() > 0 ? m_window->GetHeight() : 1);
        m_camera.SetAspect(aspect);
    }

    // 1. Initialize Vulkan 1.3 Context
    rhi::ContextCreateInfo contextInfo{
        .window = m_window,
        .appName = info.appName,
        .enableValidationLayers = info.enableValidationLayers,
        .forceValidationInRelease = info.forceValidationInRelease,
        .requireValidationLayers = info.requireValidationLayers,
        .enableSyncValidation = info.enableSyncValidation,
        .enableGpuAssistedValidation = info.enableGpuAssistedValidation,
        .enableShaderPrintf = info.enableShaderPrintf,
        .validationErrorCounter = info.validationErrorCounter
    };

    auto contextResult = rhi::Context::Create(contextInfo);
    if (!contextResult.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create Vulkan Context: {}", rhi::ContextErrorToString(contextResult.error()));
        return std::unexpected(RendererError::ContextCreationFailed);
    }
    m_context = std::move(contextResult.value());

    // 2. Initialize Swapchain
    rhi::SwapchainCreateInfo swapchainInfo{
        .context = m_context.get(),
        .window = m_window,
        .vsync = info.vsync
    };

    auto swapchainResult = rhi::Swapchain::Create(swapchainInfo);
    if (!swapchainResult.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create Swapchain: {}", rhi::SwapchainErrorToString(swapchainResult.error()));
        return std::unexpected(RendererError::SwapchainCreationFailed);
    }
    m_swapchain = std::move(swapchainResult.value());

    // 3. Initialize FrameManager
    auto frameManagerResult = rhi::FrameManager::Create(m_context.get());
    if (!frameManagerResult.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create FrameManager: {}", rhi::FrameErrorToString(frameManagerResult.error()));
        return std::unexpected(RendererError::FrameManagerCreationFailed);
    }
    m_frameManager = std::move(frameManagerResult.value());

    // 3b. Initialize TransferManager (64 MiB ring staging + timeline QFOT)
    auto transferResult = rhi::TransferManager::Create({ .context = m_context.get() });
    if (!transferResult.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create TransferManager: {}", rhi::TransferErrorToString(transferResult.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_transferManager = std::move(transferResult.value());

    // 3c. Initialize BindlessHeap (Set 0 global textures, samplers, cubemaps + permanent fallbacks)
    auto bindlessResult = rhi::BindlessHeap::Create(*m_context);
    if (!bindlessResult.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create BindlessHeap: {}", rhi::BindlessErrorToString(bindlessResult.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_bindlessHeap = std::move(bindlessResult.value());

    // 3c2. Generate Startup 128x128 GGX Split-Sum DFG BRDF LUT
    auto dfgRes = GenerateDfgLut(
        *m_context,
        *m_bindlessHeap,
        std::filesystem::path(VPX_SHADER_DIR) / "dfg_lut.comp.spv"
    );
    if (!dfgRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to generate DFG BRDF LUT: {}", DfgLutErrorToString(dfgRes.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_dfgLut = std::move(dfgRes.value());

    // 3d. Allocate ring-buffered GpuFrameUniforms Upload BDA buffer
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

    // Initialize Visibility Pass (Opaque + Alpha-Mask Direct Mesh Shader Pipelines sharing Set 0 BindlessHeap)
    auto visPassResult = VisibilityPass::Create(*m_context, {
        .meshShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "meshlet.mesh.spv",
        .fragmentShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "meshlet.frag.spv",
        .maskMeshShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "meshlet_mask.mesh.spv",
        .maskFragmentShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "meshlet_mask.frag.spv",
        .bindlessSetLayout = m_bindlessHeap->GetLayout(),
        .colorFormat = VisibilityBuffer::Format,
        .depthFormat = m_swapchain->GetDepthFormat(),
        .debugName = "VisibilityPass"
    });
    if (!visPassResult.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create VisibilityPass: {}", VisibilityPassErrorToString(visPassResult.error()));
        return std::unexpected(RendererError::PipelineCreationFailed);
    }
    m_visibilityPass = std::move(visPassResult.value());

    auto visBufferResult = VisibilityBuffer::Create(*m_context, {
        .width = m_swapchain->GetExtent().width,
        .height = m_swapchain->GetExtent().height,
        .debugName = "MainVisibilityBuffer"
    });
    if (!visBufferResult.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create Visibility Buffer: {}", VisibilityBufferErrorToString(visBufferResult.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_visibilityBuffer = std::move(visBufferResult.value());

    // Create HDR Scene Color Buffer (R16G16B16A16_SFLOAT)
    auto hdrResult = HdrColorBuffer::Create(*m_context, {
        .width = m_swapchain->GetExtent().width,
        .height = m_swapchain->GetExtent().height,
        .debugName = "HdrSceneColor"
    });
    if (!hdrResult.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create HDR Scene Color Buffer: {}", HdrColorBufferErrorToString(hdrResult.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_hdrSceneColor = std::move(hdrResult.value());

    // Create Hi-Z Pyramid (Floor-POT R32_SFLOAT) & Multi-Pass Compute Downsampler
    auto hizPyramidRes = HiZPyramid::Create(*m_context, *m_bindlessHeap, {
        .screenWidth = m_swapchain->GetExtent().width,
        .screenHeight = m_swapchain->GetExtent().height,
        .debugName = "MainHiZPyramid"
    });
    if (!hizPyramidRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create HiZPyramid: {}", HiZPyramidErrorToString(hizPyramidRes.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_hizPyramid = std::move(hizPyramidRes.value());

    auto hizPassRes = HiZPass::Create(*m_context, {
        .mip0ShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "hiz_mip0.comp.spv",
        .downsampleShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "hiz_downsample.comp.spv",
        .debugName = "MainHiZPass"
    });
    if (!hizPassRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create HiZPass: {}", HiZPassErrorToString(hizPassRes.error()));
        return std::unexpected(RendererError::PipelineCreationFailed);
    }
    m_hizPass = std::move(hizPassRes.value());

    // Create Visibility Buffer Resolve Pass (Set 0 = BindlessHeap, Set 1 = Push Descriptors)
    auto resolvePassRes = ResolvePass::Create(*m_context, {
        .shaderPath = std::filesystem::path(VPX_SHADER_DIR) / "visbuffer_resolve.comp.spv",
        .bindlessSetLayout = m_bindlessHeap->GetLayout(),
        .debugName = "VisibilityResolvePass"
    });
    if (!resolvePassRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create ResolvePass: {}", ResolvePassErrorToString(resolvePassRes.error()));
        return std::unexpected(RendererError::PipelineCreationFailed);
    }
    m_resolvePass = std::move(resolvePassRes.value());

    // Create Mesh-Shader ToneMap Pass (replaces BlitPass)
    auto toneMapPassRes = ToneMapPass::Create(*m_context, {
        .meshShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "fullscreen.mesh.spv",
        .fragmentShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "tonemap.frag.spv",
        .colorFormat = m_swapchain->GetImageFormat(),
        .debugName = "HdrToneMapPass"
    });
    if (!toneMapPassRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create ToneMapPass: {}", ToneMapPassErrorToString(toneMapPassRes.error()));
        return std::unexpected(RendererError::PipelineCreationFailed);
    }
    m_toneMapPass = std::move(toneMapPassRes.value());

    auto modelRes = MeshletModel::LoadFromFile(
        *m_context,
        *m_transferManager,
        m_bindlessHeap.get(),
        "assets/models/DragonDispersion.gltf",
        m_jobSystem
    );
    if (!modelRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to load model: {}", MeshletModelErrorToString(modelRes.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_model = std::move(modelRes->model);
    m_pendingAcquireBuffers = std::move(modelRes->receipt.buffersNeedingAcquire);
    m_pendingAcquireImages = std::move(modelRes->imageReceipt.imagesNeedingCommit);

    // Auto Frame camera to model bounds
    m_camera.LookAt(m_model->GetInitialCameraPosition(), m_model->GetBoundingCenter());

    auto cullerRes = MeshletCuller::Create(*m_context, {
        .cullShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "meshlet_cull.comp.spv",
        .finalizeShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "meshlet_cull_finalize.comp.spv",
        .bindlessSetLayout = m_bindlessHeap->GetLayout(),
        .initialCapacity = std::max(65536u, m_model->GetTotalMeshlets()),
        .debugName = "MainMeshletCuller"
    });
    if (!cullerRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create MeshletCuller: {}", MeshletCullerErrorToString(cullerRes.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_culler = std::move(cullerRes.value());

    // 6. Initialize Dear ImGui UI Layer
    ui::UiCreateInfo uiInfo{
        .window = m_window,
        .context = m_context.get(),
        .swapchain = m_swapchain.get(),
        .enableDarkTheme = true,
        .enableDocking = true,
        .enableViewports = false
    };

    auto uiResult = ui::ImGuiLayer::Create(uiInfo);
    if (!uiResult.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create ImGuiLayer: {}", ui::UiErrorToString(uiResult.error()));
        return std::unexpected(RendererError::UiCreationFailed);
    }
    m_imguiLayer = std::move(uiResult.value());

    // Initialize UI Pass
    auto uiPassRes = UiPass::Create(*m_context, {
        .imguiLayer = m_imguiLayer.get(),
        .debugName = "ImGuiUiPass"
    });
    if (!uiPassRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create UiPass: {}", UiPassErrorToString(uiPassRes.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_uiPass = std::move(uiPassRes.value());

    VkCommandBuffer initCmd = m_frameManager->GetCurrentFrame().mainCommandBuffer;
    m_tracyGpuCtx = rhi::CreateGpuProfilerContext(
        m_context->GetPhysicalDevice(),
        m_context->GetDevice(),
        m_context->GetGraphicsQueue(),
        initCmd
    );

    // Site 1: Initial history state is invalid until Frame 0 populates HiZPyramid.
    InvalidateHiZHistory();
    m_hasValidCullData = false;
    m_frozenHadPhase2 = false;

    VPX_LOG_INFO(Render, "Renderer initialized successfully");
    return {};
}

std::expected<bool, RendererError> Renderer::DrawFrame() noexcept {
    VPX_PROFILE_ZONE_COLOR("Renderer::DrawFrame", ::vpx::profile_color::Renderer);

    UpdateTimings();

    if (!m_window || m_window->IsMinimized() || m_window->GetFramebufferWidth() == 0 || m_window->GetFramebufferHeight() == 0) {
        return false;
    }

    uint32_t fbWidth = m_window ? m_window->GetFramebufferWidth() : 0;
    uint32_t fbHeight = m_window ? m_window->GetFramebufferHeight() : 0;
    VkExtent2D swapExtent = m_swapchain->GetExtent();
    if (m_resized || (fbWidth > 0 && fbHeight > 0 && (fbWidth != swapExtent.width || fbHeight != swapExtent.height))) {
        HandleResize(fbWidth, fbHeight);
    }

    // 1. Begin Frame (CPU Timeline Semaphore Wait & Command Pool Reset)
    auto beginResult = m_frameManager->BeginFrame();
    if (!beginResult.has_value()) {
        VPX_LOG_ERROR(Render, "BeginFrame failed: {}", rhi::FrameErrorToString(beginResult.error()));
        return std::unexpected(RendererError::FrameBeginFailed);
    }

    uint32_t currentFrameIndex = m_frameManager->GetCurrentFrameIndex();
    m_retiredModels[currentFrameIndex].reset();
    if (m_bindlessHeap) {
        uint64_t completedTimeline = 0;
        VkResult semRes = vkGetSemaphoreCounterValue(
            m_context->GetDevice(), m_frameManager->GetTimelineSemaphore(), &completedTimeline
        );
        VPX_VK_CHECK(semRes, "vkGetSemaphoreCounterValue (BindlessHeap GC)");
        if (semRes == VK_SUCCESS) {
            m_bindlessHeap->CollectGarbage(completedTimeline);
        }
    }

    if (m_asyncState && m_transferManager) {
        std::optional<AsyncLoadState::PendingModelSwap> readySwap;
        {
            std::lock_guard<std::mutex> lock(m_asyncState->mutex);
            if (m_asyncState->pendingSwap.has_value()) {
                const uint64_t reqTimeline = std::max(
                    m_asyncState->pendingSwap->receipt.timelineValue,
                    m_asyncState->pendingSwap->imageReceipt.timelineValue
                );
                if (reqTimeline == 0 || m_transferManager->IsComplete(reqTimeline)) {
                    readySwap = std::move(m_asyncState->pendingSwap);
                    m_asyncState->pendingSwap.reset();
                }
            }
        }
        if (readySwap.has_value()) {
            if (m_model && m_bindlessHeap) {
                m_model->RetireTextures(*m_bindlessHeap, m_frameManager->GetCurrentTimelineValue());
            }
            m_retiredModels[currentFrameIndex] = std::move(m_model);
            m_model = std::move(readySwap->model);
            m_pendingAcquireBuffers.insert(
                m_pendingAcquireBuffers.end(),
                readySwap->receipt.buffersNeedingAcquire.begin(),
                readySwap->receipt.buffersNeedingAcquire.end()
            );
            m_pendingAcquireImages.insert(
                m_pendingAcquireImages.end(),
                readySwap->imageReceipt.imagesNeedingCommit.begin(),
                readySwap->imageReceipt.imagesNeedingCommit.end()
            );
            m_camera.LookAt(m_model->GetInitialCameraPosition(), m_model->GetBoundingCenter());
            // Site 3: New scene geometry invalidates previous-frame Hi-Z & frozen cull state.
            InvalidateHiZHistory();
            m_hasValidCullData = false;
            m_frozenHadPhase2 = false;
            if (m_culler) {
                m_culler->GetSettings().freezeView = false;
            }
        }
    }

    if (!m_culler->GetSettings().freezeView || !m_hasValidCullData) {
        m_culler->ReadbackTelemetry(currentFrameIndex);
    }

    float deltaTime = m_frameTimeMs * 0.001f;
    UpdateCameraAndUi(deltaTime);

    // Ensure culler ID buffers fit active model BEFORE AcquireNextImage so growth/failure
    // cannot leave an acquired swapchain image or signaled semaphore orphaned.
    if (auto capRes = m_culler->EnsureCapacity(m_model->GetTotalMeshlets()); !capRes.has_value()) {
        VPX_LOG_ERROR(Render, "MeshletCuller::EnsureCapacity failed: {}", MeshletCullerErrorToString(capRes.error()));
        return std::unexpected(RendererError::FrameBeginFailed);
    }

    auto& currentFrame = m_frameManager->GetCurrentFrame();
    VkCommandBuffer cmd = currentFrame.mainCommandBuffer;

    // 2. Acquire Next Swapchain Image
    uint32_t imageIndex = 0;
    VkResult acquireRes = m_swapchain->AcquireNextImage(currentFrame.imageAvailableSemaphore, &imageIndex);
    if (acquireRes == VK_ERROR_OUT_OF_DATE_KHR) {
        HandleResize(m_window->GetFramebufferWidth(), m_window->GetFramebufferHeight());
        return false;
    } else if (acquireRes != VK_SUCCESS && acquireRes != VK_SUBOPTIMAL_KHR) {
        VPX_LOG_ERROR(Render, "Failed to acquire swapchain image");
        return std::unexpected(RendererError::SwapchainCreationFailed);
    }

    // Drain QFOT acquire barriers only after AcquireNextImage succeeds so cmd is guaranteed to be submitted
    if (!m_pendingAcquireBuffers.empty() && m_transferManager) {
        m_transferManager->RecordAcquireBarriers(cmd, m_pendingAcquireBuffers);
        m_pendingAcquireBuffers.clear();
    }
    if (!m_pendingAcquireImages.empty() && m_transferManager) {
        m_transferManager->RecordImageAcquireAndMipgen(cmd, m_pendingAcquireImages);
        m_pendingAcquireImages.clear();
    }

    // 3. Upload FrameUniforms BDA Ring Slot & determine Two-Phase Hi-Z execution mode
    const bool freezeView = m_culler->GetSettings().freezeView;
    const bool runCulling = !(freezeView && m_hasValidCullData);
    const bool hizAvailable = (m_hizPass != nullptr && m_hizPyramid != nullptr &&
                               m_hizPyramid->GetBindlessHandle().IsValid());
    const bool useHiZ = m_enableHiZ && hizAvailable;
    const bool runTwoPhase = runCulling
        ? (useHiZ && m_enableTwoPhase && m_historyValid)
        : m_frozenHadPhase2;
    const bool buildEndOfFrameHiZ = runCulling && useHiZ;

    const glm::mat4 model = glm::mat4(1.0f);
    const glm::mat4& view = m_camera.GetViewMatrix();
    const glm::mat4& proj = m_camera.GetProjectionMatrix();
    const glm::mat4 mvp = m_camera.GetViewProjectionMatrix() * model;
    const glm::vec4 projParams(
        proj[0][0],
        std::abs(proj[1][1]),
        m_camera.GetNearPlane(),
        m_camera.GetFarPlane()
    );
    const glm::uvec4 hizParams = hizAvailable
        ? glm::uvec4(m_hizPyramid->GetWidth(), m_hizPyramid->GetHeight(), m_hizPyramid->GetMipCount(), m_hizPyramid->GetBindlessIndex())
        : glm::uvec4(0u);

    uint32_t hizFlags = 0u;
    if (useHiZ) {
        hizFlags |= k_HiZFlagEnableHiZ;
        if (m_enableTwoPhase) {
            hizFlags |= k_HiZFlagEnableTwoPhase;
        }
        if (m_historyValid) {
            hizFlags |= k_HiZFlagHistoryValid;
        }
    }

    const uint32_t cullingFlags = m_culler->UpdateCullingParams(currentFrameIndex, m_camera);

    const size_t frameSlotOffset = static_cast<size_t>(currentFrameIndex) * k_FrameUniformsSlotStride;
    const VkDeviceAddress frameUniformsAddr = m_frameUniformsBuffer->GetDeviceAddress() + frameSlotOffset;
    const GpuFrameUniforms frameUniforms{
        .viewProj = mvp,
        .invViewProj = glm::inverse(mvp),
        .modelMatrix = model,
        .cameraPosAndExposure = glm::vec4(m_camera.GetPosition(), m_exposureEV),
        .sunDirAndIntensity = glm::vec4(glm::normalize(glm::vec3(0.577f, 0.707f, 0.408f)), 3.0f),
        .sunColorAndSkyFallback = glm::vec4(1.0f, 0.96f, 0.90f, 1.0f),
        .vertexPositionsAddr = m_model->GetVertexPositionBufferAddress(),
        .vertexAttributesAddr = m_model->GetVertexAttributeBufferAddress(),
        .meshletsAddr = m_model->GetMeshletBufferAddress(),
        .meshletVerticesAddr = m_model->GetMeshletVerticesAddress(),
        .meshletTrianglesAddr = m_model->GetMeshletTrianglesAddress(),
        .meshletBoundsAddr = m_model->GetMeshletBoundsAddress(),
        .materialsAddr = m_model->GetMaterialBufferAddress(),
        .cullingParamsAddr = m_culler->GetCullingParamsAddress(currentFrameIndex),
        .cullingOutputAddr = m_culler->GetCullingOutputAddress(currentFrameIndex),
        .dfgLutTexIdx = m_dfgLut.handle.IsValid() ? m_dfgLut.handle.GetIndex() : 0u,
        .prefilteredEnvCubemapIdx = 0,
        .debugMode = m_debugMode,
        .toneMapMode = m_toneMapMode,
        .totalMeshlets = m_model->GetTotalMeshlets(),
        .opaqueMeshletCount = m_model->GetOpaqueMeshletCount(),
        .maskMeshletCount = m_model->GetMaskMeshletCount(),
        .time = m_totalTime,
        .view = view,
        .prevView = m_historyValid ? m_prevView : view,
        .prevViewProj = m_historyValid ? m_prevViewProj : mvp,
        .projParams = projParams,
        .prevProjParams = m_historyValid ? m_prevProjParams : projParams,
        .hizParams = hizParams,
        .visibleOpaqueIdsAddr = m_culler->GetVisibleOpaqueIdsAddress(),
        .visibleMaskIdsAddr = m_culler->GetVisibleMaskIdsAddress(),
        .phase2CandidatesAddr = m_culler->GetPhase2CandidateIdsAddress(),
        .hizFlags = hizFlags
    };
    m_frameUniformsBuffer->Upload(&frameUniforms, sizeof(GpuFrameUniforms), frameSlotOffset);

    // Barrier: GpuFrameUniforms ring slot, HOST_WRITE -> COMPUTE/MESH/FRAGMENT shader storage reads
    const VkBufferMemoryBarrier2 frameUboBarrier{
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
        .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                        VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = m_frameUniformsBuffer->GetHandle(),
        .offset = frameSlotOffset,
        .size = sizeof(GpuFrameUniforms)
    };
    const VkDependencyInfo frameUboDep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .bufferMemoryBarrierCount = 1u,
        .pBufferMemoryBarriers = &frameUboBarrier
    };
    vkCmdPipelineBarrier2(cmd, &frameUboDep);

    if (runCulling) {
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

    // 4. Record Two-Phase DAG (Phase 1 Vis -> Mid Hi-Z -> Phase 2 Cull/Vis -> End Hi-Z -> Resolve -> ToneMap -> UI)
    RecordRenderPasses(
        cmd,
        currentFrameIndex,
        imageIndex,
        pushConstants,
        frameUniformsAddr,
        cullingFlags,
        runCulling,
        runTwoPhase,
        buildEndOfFrameHiZ
    );

    // 5. Submit Frame to Graphics Queue
    VkSemaphore renderFinishedSemaphore = m_swapchain->GetRenderFinishedSemaphore(imageIndex);
    if (m_frameManager->SubmitFrame(m_context->GetGraphicsQueue(), renderFinishedSemaphore) != VK_SUCCESS) {
        VPX_LOG_ERROR(Render, "Failed to submit frame to graphics queue");
        return std::unexpected(RendererError::SubmitFailed);
    }

    // Update previous-frame Hi-Z history & frozen-cut metadata once submission succeeds
    if (runCulling) {
        m_hasValidCullData = true;
        m_frozenHadPhase2 = runTwoPhase;
        m_prevView = view;
        m_prevViewProj = mvp;
        m_prevProjParams = projParams;
        m_historyValid = buildEndOfFrameHiZ;
    }

    // 6. Present Frame to Swapchain Surface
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
    if (!m_jobSystem || !m_context || !m_transferManager || !m_asyncState) {
        VPX_LOG_WARN(Render, "RequestModelLoadAsync ignored: JobSystem or TransferManager unavailable");
        return;
    }

    {
        std::lock_guard<std::mutex> lock(m_asyncState->mutex);
        ++m_asyncState->inFlight;
    }

    m_jobSystem->SubmitIoTask([this, path = gltfPath]() noexcept {
        auto bakedRes = MeshletModel::BakeFromFile(path, m_jobSystem, m_context->GetGpuInfo().textureCompressionBC);
        if (bakedRes.has_value()) {
            auto uploadRes = MeshletModel::CreateFromBakedScene(
                *m_context, *m_transferManager, m_bindlessHeap.get(), bakedRes.value()
            );
            if (uploadRes.has_value()) {
                std::optional<AsyncLoadState::PendingModelSwap> superseded;
                {
                    std::lock_guard<std::mutex> lock(m_asyncState->mutex);
                    superseded = std::move(m_asyncState->pendingSwap);
                    m_asyncState->pendingSwap = AsyncLoadState::PendingModelSwap{
                        .model = std::move(uploadRes->model),
                        .receipt = std::move(uploadRes->receipt),
                        .imageReceipt = std::move(uploadRes->imageReceipt)
                    };
                }
                if (superseded.has_value()) {
                    const uint64_t waitTimeline = std::max(
                        superseded->receipt.timelineValue,
                        superseded->imageReceipt.timelineValue
                    );
                    if (waitTimeline > 0) {
                        m_transferManager->WaitUntilComplete(waitTimeline);
                    }
                    if (superseded->model && m_bindlessHeap) {
                        superseded->model->RetireTextures(*m_bindlessHeap, 0);
                    }
                    superseded.reset();
                }
            }
        }

        {
            std::lock_guard<std::mutex> lock(m_asyncState->mutex);
            if (m_asyncState->inFlight > 0) {
                --m_asyncState->inFlight;
            }
        }
        m_asyncState->cv.notify_all();
    });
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

void Renderer::UpdateCameraAndUi(float deltaTime) noexcept {
    // Begin ImGui frame BEFORE m_camera.Update() so io.MouseWheel and WantCapture*
    // are populated for the current frame (ImGui::EndFrame() resets io.MouseWheel to 0).
    m_imguiLayer->BeginFrame();

    if (m_window) {
        m_camera.Update(*m_window, deltaTime);
    }

    const glm::vec3& camPos = m_camera.GetPosition();
    const glm::vec3& camTarget = m_camera.GetTarget();

    ui::CameraDiagnosticsInfo camInfo{
        .mode = (m_camera.GetMode() == CameraMode::Orbit) ? 0 : 1,
        .posX = camPos.x,
        .posY = camPos.y,
        .posZ = camPos.z,
        .targetX = camTarget.x,
        .targetY = camTarget.y,
        .targetZ = camTarget.z,
        .moveSpeed = m_camera.GetMoveSpeed(),
        .mouseSensitivity = m_camera.GetSensitivity(),
        .requestReset = false
    };

    auto& cullerSettings = m_culler->GetSettings();
    const auto& telemetry = m_culler->GetLastTelemetry();
    ui::CullingDiagnosticsInfo cullingInfo{
        .totalMeshlets = m_model ? m_model->GetTotalMeshlets() : 0u,
        .visibleMeshlets = telemetry.visibleMeshlets,
        .frustumCulled = telemetry.frustumCulled,
        .coneCulled = telemetry.coneCulled,
        .phase1Occluded = telemetry.phase1Occluded,
        .phase1Visible = telemetry.phase1Visible,
        .phase2Rescued = telemetry.phase2Rescued,
        .hizWidth = m_hizPyramid ? m_hizPyramid->GetWidth() : 0u,
        .hizHeight = m_hizPyramid ? m_hizPyramid->GetHeight() : 0u,
        .hizMipCount = m_hizPyramid ? m_hizPyramid->GetMipCount() : 0u,
        .historyValid = m_historyValid,
        .enableFrustum = cullerSettings.enableFrustum,
        .enableCone = cullerSettings.enableCone,
        .enableHiZ = m_enableHiZ,
        .enableTwoPhase = m_enableTwoPhase,
        .freezeCullingView = cullerSettings.freezeView
    };

    ui::RenderDiagnosticsInfo renderInfo{
        .debugMode = m_debugMode,
        .toneMapMode = m_toneMapMode,
        .exposureEV = m_exposureEV,
        .hizMipPreview = m_hizMipPreview,
        .hizMipCount = m_hizPyramid ? m_hizPyramid->GetMipCount() : 0u
    };

    const auto& gpuInfo = m_context->GetGpuInfo();
    double vramGB = static_cast<double>(gpuInfo.vramBytes) / (1024.0 * 1024.0 * 1024.0);
    m_imguiLayer->DrawDiagnostics(m_frameTimeMs, m_fps, vramGB, gpuInfo.name, &camInfo, &cullingInfo, &renderInfo);
    m_imguiLayer->EndFrame();

    m_debugMode = renderInfo.debugMode;
    m_toneMapMode = renderInfo.toneMapMode;
    m_exposureEV = renderInfo.exposureEV;
    m_hizMipPreview = renderInfo.hizMipPreview;

    if (!m_enableHiZ && cullingInfo.enableHiZ) {
        InvalidateHiZHistory();
    }
    m_enableHiZ = cullingInfo.enableHiZ;
    m_enableTwoPhase = cullingInfo.enableTwoPhase;

    cullerSettings.enableFrustum = cullingInfo.enableFrustum;
    cullerSettings.enableCone = cullingInfo.enableCone;
    cullerSettings.freezeView = cullingInfo.freezeCullingView;

    CameraMode selectedMode = (camInfo.mode == 0) ? CameraMode::Orbit : CameraMode::Fly;
    if (selectedMode != m_camera.GetMode()) {
        m_camera.SetMode(selectedMode);
    }
    m_camera.SetMoveSpeed(camInfo.moveSpeed);
    m_camera.SetSensitivity(camInfo.mouseSensitivity);

    if (camInfo.requestReset) {
        m_camera.LookAt(glm::vec3(0.0f, 1.5f, 3.5f), glm::vec3(0.0f, 0.0f, 0.0f));
        // Site 4: Camera teleport/reset invalidates previous-frame Hi-Z reprojection.
        InvalidateHiZHistory();
    }
}

void Renderer::RecordRenderPasses(
    VkCommandBuffer cmd,
    uint32_t frameIndex,
    uint32_t imageIndex,
    const MeshletPushConstants& pushConstants,
    VkDeviceAddress frameUniformsAddr,
    uint32_t cullingFlags,
    bool runCulling,
    bool runTwoPhase,
    bool buildEndOfFrameHiZ
) noexcept {

    const auto& swapchainImages = m_swapchain->GetImages();
    VkImage colorImage = swapchainImages[imageIndex].image;
    VkImageView colorView = swapchainImages[imageIndex].view;
    VkExtent2D extent = m_swapchain->GetExtent();
    VkDescriptorSet bindlessSet = m_bindlessHeap ? m_bindlessHeap->GetDescriptorSet() : VK_NULL_HANDLE;

    // 1. Phase 1 Visibility Pass (LOAD_OP_CLEAR, Slots 0/1)
    m_visibilityPass->Execute(cmd, VisibilityPassParams{
        .visibilityBuffer = *m_visibilityBuffer,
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
    if (runTwoPhase) {
        if (runCulling && m_hizPass && m_hizPyramid) {
            // B3a / B3b .. B4: Build Mid-Frame Hi-Z from Phase 1 Depth
            m_hizPass->Execute(cmd, HiZPassParams{
                .depthImage = m_swapchain->GetDepthImage(),
                .depthImageView = m_swapchain->GetDepthImageView(),
                .depthExtent = extent,
                .hizPyramid = *m_hizPyramid,
                .gpuProfileCtx = m_tracyGpuCtx,
                .transitionDepthToReadOnly = true
            });

            // B4b -> Phase 2 Cull (vkCmdDispatchIndirect) -> B4f -> Finalize 2 -> B5c
            m_culler->RecordPhase2Cull(
                cmd,
                frameIndex,
                bindlessSet,
                frameUniformsAddr,
                cullingFlags,
                m_tracyGpuCtx
            );
        }

        // B5a / B5b -> Phase 2 Visibility Pass (LOAD_OP_LOAD preserves Phase 1 Depth & VisBuf)
        m_visibilityPass->Execute(cmd, VisibilityPassParams{
            .visibilityBuffer = *m_visibilityBuffer,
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
            .depthWasReadByCompute = runCulling
        });
    }

    if (runCulling) {
        m_culler->RecordTelemetryCopy(cmd, frameIndex);
    }

    // 1c. End-of-Frame Hi-Z Pyramid Build (unconditional MVP; builds next frame's prevHiZ from final Depth)
    if (buildEndOfFrameHiZ && m_hizPass && m_hizPyramid) {
        // B6 / B6c .. B7: Transition final Depth -> DEPTH_READ_ONLY_OPTIMAL & rebuild HiZPyramid
        m_hizPass->Execute(cmd, HiZPassParams{
            .depthImage = m_swapchain->GetDepthImage(),
            .depthImageView = m_swapchain->GetDepthImageView(),
            .depthExtent = extent,
            .hizPyramid = *m_hizPyramid,
            .gpuProfileCtx = m_tracyGpuCtx,
            .transitionDepthToReadOnly = true
        });
    }

    // 2. Resolve Pass (B6b: VisBuf COLOR_ATTACHMENT_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL, Set 0 = BindlessHeap)
    // Only expose hizTexIdx to debug mip preview when HiZPyramid is actually in SHADER_READ_ONLY_OPTIMAL
    // (avoids sampling UNDEFINED layout after resize-while-frozen or when Hi-Z is disabled).
    const bool hizReadyForPreview = (m_hizPyramid != nullptr) && (m_historyValid || buildEndOfFrameHiZ);
    m_resolvePass->Execute(cmd, ResolvePassParams{
        .visibilityBuffer = *m_visibilityBuffer,
        .hdrColorBuffer = *m_hdrSceneColor,
        .bindlessDescriptorSet = bindlessSet,
        .frameUniformsAddress = frameUniformsAddr,
        .screenExtent = extent,
        .hizTexIdx = hizReadyForPreview ? m_hizPyramid->GetBindlessIndex() : 0u,
        .hizMipPreview = m_hizMipPreview,
        .hizExtent = hizReadyForPreview ? m_hizPyramid->GetExtent() : VkExtent2D{ 0, 0 },
        .gpuProfileCtx = m_tracyGpuCtx
    });

    // 3. ToneMap Pass (Mesh Shader Fullscreen Triangle -> Swapchain COLOR_ATTACHMENT_OPTIMAL)
    m_toneMapPass->Execute(cmd, ToneMapPassParams{
        .srcHdrColor = *m_hdrSceneColor,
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
        .enabled = true,
        .gpuProfileCtx = m_tracyGpuCtx
    });

    VPX_GPU_PROFILE_COLLECT(m_tracyGpuCtx, cmd);
}

void Renderer::HandleResize(uint32_t width, uint32_t height) noexcept {
    if (width == 0 || height == 0) return;

    if (m_context && m_context->GetDevice() != VK_NULL_HANDLE) {
        VPX_VK_CHECK(vkDeviceWaitIdle(m_context->GetDevice()), "vkDeviceWaitIdle (Renderer::HandleResize)");
    }

    if (auto res = m_swapchain->Recreate(width, height); !res) {
        VPX_LOG_ERROR(Render, "Swapchain recreation failed ({}x{}): {}", width, height,
        rhi::SwapchainErrorToString(res.error()));
        return;
    }
    VkExtent2D newExtent = m_swapchain->GetExtent();

    if (auto res = m_visibilityBuffer->Resize(newExtent.width, newExtent.height); !res) {
        VPX_LOG_ERROR(Render, "VisibilityBuffer resize failed: {}",
        VisibilityBufferErrorToString(res.error()));
    }
    if (auto res = m_hdrSceneColor->Resize(newExtent.width, newExtent.height); !res) {
        VPX_LOG_ERROR(Render, "HdrColorBuffer resize failed: {}", HdrColorBufferErrorToString(res.error()));
    }
    if (m_hizPyramid) {
        if (auto res = m_hizPyramid->Resize(newExtent.width, newExtent.height); !res) {
            VPX_LOG_ERROR(Render, "HiZPyramid resize failed: {}", HiZPyramidErrorToString(res.error()));
            m_hizMipPreview = -1;
        } else if (m_hizMipPreview >= static_cast<int32_t>(m_hizPyramid->GetMipCount())) {
            m_hizMipPreview = static_cast<int32_t>(m_hizPyramid->GetMipCount()) - 1;
        }
    }

    // Site 2: Swapchain/depth/HiZPyramid resize invalidates previous-frame Hi-Z history.
    InvalidateHiZHistory();

    m_camera.SetAspect(static_cast<float>(newExtent.width) / static_cast<float>(newExtent.height));
    m_resized = false;
}

void Renderer::OnResize(uint32_t width, uint32_t height) noexcept {
    m_resized = true;
    if (width > 0 && height > 0) {
        m_camera.SetAspect(static_cast<float>(width) / static_cast<float>(height));
    }
}

} // End of namespace vpx::renderer
