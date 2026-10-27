#include "renderer.h"
#include "core/profiler.h"
#include "rhi/vulkan/tracy_gpu.h"
#include "core/logging.h"
#include "scene/meshlet.h"
#include "assets/loaders/gltf_loader.h"

namespace vpx::renderer {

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

Renderer::Renderer(Renderer&& other) noexcept
    : m_window(other.m_window)
    , m_context(std::move(other.m_context))
    , m_swapchain(std::move(other.m_swapchain))
    , m_frameManager(std::move(other.m_frameManager))
    , m_visibilityPass(std::move(other.m_visibilityPass))
    , m_resolvePass(std::move(other.m_resolvePass))
    , m_blitPass(std::move(other.m_blitPass))
    , m_uiPass(std::move(other.m_uiPass))
    , m_imguiLayer(std::move(other.m_imguiLayer))
    , m_tracyGpuCtx(other.m_tracyGpuCtx)
    , m_model(std::move(other.m_model))
    , m_cullingParamsBuffer(std::move(other.m_cullingParamsBuffer))
    , m_cullingOutputBuffer(std::move(other.m_cullingOutputBuffer))
    , m_visibilityBuffer(std::move(other.m_visibilityBuffer))
    , m_hdrSceneColor(std::move(other.m_hdrSceneColor))
    , m_enableFrustumCulling(other.m_enableFrustumCulling)
    , m_enableConeCulling(other.m_enableConeCulling)
    , m_freezeCullingView(other.m_freezeCullingView)
    , m_visibleMeshlets(other.m_visibleMeshlets)
    , m_clearColor(other.m_clearColor)
    , m_resized(other.m_resized)
    , m_lastFrameTime(other.m_lastFrameTime)
    , m_frameTimeMs(other.m_frameTimeMs)
    , m_fps(other.m_fps)
    , m_totalTime(other.m_totalTime) {

    other.m_window = nullptr;
    other.m_tracyGpuCtx = nullptr;
    other.m_resized = false;
    other.m_visibleMeshlets = 0;
    other.m_freezeCullingView = false;
    other.m_totalTime = 0.0f;
}

Renderer& Renderer::operator=(Renderer&& other) noexcept {
    if (this != &other) {
        Shutdown(); // Clean up current resources before taking ownership

        m_window = other.m_window;
        m_context = std::move(other.m_context);
        m_swapchain = std::move(other.m_swapchain);
        m_frameManager = std::move(other.m_frameManager);
        m_visibilityPass = std::move(other.m_visibilityPass);
        m_resolvePass = std::move(other.m_resolvePass);
        m_blitPass = std::move(other.m_blitPass);
        m_uiPass = std::move(other.m_uiPass);
        m_imguiLayer = std::move(other.m_imguiLayer);
        m_tracyGpuCtx = other.m_tracyGpuCtx;

        m_model = std::move(other.m_model);
        m_cullingParamsBuffer = std::move(other.m_cullingParamsBuffer);
        m_cullingOutputBuffer = std::move(other.m_cullingOutputBuffer);
        m_visibilityBuffer = std::move(other.m_visibilityBuffer);
        m_hdrSceneColor = std::move(other.m_hdrSceneColor);
        m_enableFrustumCulling = other.m_enableFrustumCulling;
        m_enableConeCulling = other.m_enableConeCulling;
        m_freezeCullingView = other.m_freezeCullingView;
        m_visibleMeshlets = other.m_visibleMeshlets;

        m_clearColor = other.m_clearColor;
        m_resized = other.m_resized;
        m_lastFrameTime = other.m_lastFrameTime;
        m_frameTimeMs = other.m_frameTimeMs;
        m_fps = other.m_fps;
        m_totalTime = other.m_totalTime;

        other.m_window = nullptr;
        other.m_tracyGpuCtx = nullptr;
        other.m_resized = false;
        other.m_visibleMeshlets = 0;
        other.m_freezeCullingView = false;
        other.m_totalTime = 0.0f;
    }
    return *this;
}

void Renderer::Shutdown() noexcept {
    // 1. Wait for GPU to finish all in-flight rendering work first
    if (m_context && m_context->GetDevice() != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_context->GetDevice());
    }

    // 2. Destroy Tracy GPU Profiler Context (frees Vulkan query pools)
    if (m_tracyGpuCtx != nullptr) {
        rhi::DestroyGpuProfilerContext(m_tracyGpuCtx);
        m_tracyGpuCtx = nullptr;
    }

    // 3. Destroy all GPU Meshlet BDA Buffers (Must happen while VMA allocator is alive)
    m_model.reset();
    m_cullingParamsBuffer.reset();
    m_cullingOutputBuffer.reset();
    m_visibilityBuffer.reset();
    m_hdrSceneColor.reset();
    m_visibleMeshlets = 0;

    // 4. Destroy Graphics Pipeline (frees VkPipeline and VkPipelineLayout)
    m_visibilityPass.reset();
    m_resolvePass.reset();
    m_blitPass.reset();
    m_uiPass.reset();

    // 5. Destroy ImGui UI Layer (frees ImGui descriptor pool and fonts)
    m_imguiLayer.reset();

    // 6. Destroy Frame Manager (frees timeline semaphores, command pools, and command buffers)
    m_frameManager.reset();

    // 7. Destroy Swapchain (frees swapchain images, image views, and depth buffers)
    m_swapchain.reset();

    // 8. Destroy Context (frees VMA Allocator, VkDevice, Queues, and VkInstance)
    m_context.reset();
    m_resized = false;
    m_totalTime = 0.0f;
    m_frameTimeMs = 0.0f;
    m_fps = 0.0f;

    m_window = nullptr;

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

    // Initialize Camera Aspect Ratio from Window
    if (m_window) {
        float aspect = static_cast<float>(m_window->GetWidth()) / static_cast<float>(m_window->GetHeight() > 0 ? m_window->GetHeight() : 1);
        m_camera.SetAspect(aspect);
    }

    // 1. Initialize Vulkan 1.3 Context
    rhi::ContextCreateInfo contextInfo{
        .window = m_window,
        .appName = info.appName,
        .enableValidationLayers = info.enableValidationLayers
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

    // Initialize Visibility Pass (Mesh Shader Pipeline)
    auto visPassResult = VisibilityPass::Create(*m_context, {
        .taskShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "meshlet.task.spv",
        .meshShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "meshlet.mesh.spv",
        .fragmentShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "meshlet.frag.spv",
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

    // Create Visibility Buffer Resolve Pass
    auto resolvePassRes = ResolvePass::Create(*m_context, {
        .shaderPath = std::filesystem::path(VPX_SHADER_DIR) / "visbuffer_resolve.comp.spv",
        .debugName = "VisibilityResolvePass"
    });
    if (!resolvePassRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create ResolvePass: {}", ResolvePassErrorToString(resolvePassRes.error()));
        return std::unexpected(RendererError::PipelineCreationFailed);
    }
    m_resolvePass = std::move(resolvePassRes.value());

    // Create HDR to Swapchain Blit Pass
    auto blitPassRes = BlitPass::Create(*m_context, {
        .debugName = "HdrToSwapchainBlitPass"
    });
    if (!blitPassRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create BlitPass: {}", BlitPassErrorToString(blitPassRes.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_blitPass = std::move(blitPassRes.value());

    auto modelRes = MeshletModel::LoadFromFile(*m_context, "src/assets/models/bistro.gltf");
    if (!modelRes.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to load model: {}", MeshletModelErrorToString(modelRes.error()));
        return std::unexpected(RendererError::InitializationFailed);
    }
    m_model = std::move(modelRes.value());

    // Auto Frame camera to model bounds
    m_camera.LookAt(m_model->GetInitialCameraPosition(), m_model->GetBoundingCenter());

    // Culling Parameters & Outputs Buffer
    auto cpBufRes = rhi::Buffer::Create({
        .context = m_context.get(),
        .size = rhi::k_MaxFramesInFlight * sizeof(GpuCullingParams),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = "Culling_ParamsBuffer"
    });
    m_cullingParamsBuffer = std::move(cpBufRes.value());

    auto coBufRes = rhi::Buffer::Create({
        .context = m_context.get(),
        .size = rhi::k_MaxFramesInFlight * 64,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .memoryType = rhi::BufferMemoryType::Readback,
        .debugName = "Culling_OutputsBuffer"
    });
    m_cullingOutputBuffer = std::move(coBufRes.value());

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
    ReadbackTelemetry(currentFrameIndex);

    float deltaTime = m_frameTimeMs * 0.001f;
    UpdateCameraAndUi(deltaTime);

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

    // 3. Prepare Culling & Push Constants
    glm::mat4 model = glm::mat4(1.0f);
    glm::mat4 mvp = m_camera.GetViewProjectionMatrix() * model;
    MeshletPushConstants pushConstants = PrepareCullingAndConstants(cmd, currentFrameIndex, mvp, model);

    // 4. Record 4-Pass Pipeline (Visibility -> Resolve -> Blit -> UI)
    RecordRenderPasses(cmd, imageIndex, pushConstants);

    // 5. Submit Frame to Graphics Queue
    VkSemaphore renderFinishedSemaphore = m_swapchain->GetRenderFinishedSemaphore(imageIndex);
    if (m_frameManager->SubmitFrame(m_context->GetGraphicsQueue(), renderFinishedSemaphore) != VK_SUCCESS) {
        VPX_LOG_ERROR(Render, "Failed to submit frame to graphics queue");
        return std::unexpected(RendererError::SubmitFailed);
    }

    // 6. Present Frame to Swapchain Surface
    VkResult presentRes = m_swapchain->QueuePresent(m_context->GetPresentQueue(), imageIndex);
    if (presentRes == VK_ERROR_OUT_OF_DATE_KHR || presentRes == VK_SUBOPTIMAL_KHR) {
        HandleResize(m_window->GetFramebufferWidth(), m_window->GetFramebufferHeight());
    }

    VPX_PROFILE_FRAME_END();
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

void Renderer::ReadbackTelemetry(uint32_t frameIndex) noexcept {
    const auto* mappedOutputs = reinterpret_cast<const uint32_t*>(m_cullingOutputBuffer->GetMappedData());
    if (mappedOutputs) {
        m_visibleMeshlets = mappedOutputs[(frameIndex * 64) / sizeof(uint32_t)];
    }
}

void Renderer::UpdateCameraAndUi(float deltaTime) noexcept {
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

    ui::CullingDiagnosticsInfo cullingInfo{
        .totalMeshlets = m_model ? m_model->GetTotalMeshlets() : 0,
        .visibleMeshlets = m_visibleMeshlets,
        .enableFrustum = m_enableFrustumCulling,
        .enableCone = m_enableConeCulling,
        .freezeCullingView = m_freezeCullingView
    };

    m_imguiLayer->BeginFrame();
    const auto& gpuInfo = m_context->GetGpuInfo();
    double vramGB = static_cast<double>(gpuInfo.vramBytes) / (1024.0 * 1024.0 * 1024.0);
    m_imguiLayer->DrawDiagnostics(m_frameTimeMs, m_fps, vramGB, gpuInfo.name, &camInfo, &cullingInfo, &m_debugMode);
    m_imguiLayer->EndFrame();

    m_enableFrustumCulling = cullingInfo.enableFrustum;
    m_enableConeCulling = cullingInfo.enableCone;
    m_freezeCullingView = cullingInfo.freezeCullingView;

    CameraMode selectedMode = (camInfo.mode == 0) ? CameraMode::Orbit : CameraMode::Fly;
    if (selectedMode != m_camera.GetMode()) {
        m_camera.SetMode(selectedMode);
    }
    m_camera.SetMoveSpeed(camInfo.moveSpeed);
    m_camera.SetSensitivity(camInfo.mouseSensitivity);

    if (camInfo.requestReset) {
        m_camera.LookAt(glm::vec3(0.0f, 1.5f, 3.5f), glm::vec3(0.0f, 0.0f, 0.0f));
    }
}

MeshletPushConstants Renderer::PrepareCullingAndConstants(
    VkCommandBuffer cmd,
    uint32_t frameIndex,
    const glm::mat4& mvp,
    const glm::mat4& model) noexcept {

    GpuCullingParams currentParams{
        .cameraPos = glm::vec4(m_camera.GetPosition(), 1.0f)
    };
    const auto planes = m_camera.GetFrustumPlanes();
    std::ranges::copy(planes, currentParams.frustumPlanes);

    if (!m_freezeCullingView) {
        m_frozenCullingParams = currentParams;
    }

    size_t paramsOffset = frameIndex * sizeof(GpuCullingParams);
    m_cullingParamsBuffer->Upload(&m_frozenCullingParams, sizeof(GpuCullingParams), paramsOffset);

    size_t outputOffset = frameIndex * 64;
    vkCmdFillBuffer(cmd, m_cullingOutputBuffer->GetHandle(), outputOffset, sizeof(uint32_t), 0);

    VkMemoryBarrier2 cullingBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    };
    VkDependencyInfo cullingDependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .pNext = nullptr,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &cullingBarrier
    };
    vkCmdPipelineBarrier2(cmd, &cullingDependency);

    uint32_t cullingFlags = 0;
    if (m_enableFrustumCulling) cullingFlags |= (1u << 0);
    if (m_enableConeCulling)    cullingFlags |= (1u << 1);
    if (m_freezeCullingView)    cullingFlags |= (1u << 2);

    return MeshletPushConstants{
        .modelViewProjection = mvp,
        .modelMatrix = model,
        .vertexBufferAddress = m_model->GetVertexBufferAddress(),
        .meshletBufferAddress = m_model->GetMeshletBufferAddress(),
        .meshletVerticesAddress = m_model->GetMeshletVerticesAddress(),
        .meshletTrianglesAddress = m_model->GetMeshletTrianglesAddress(),
        .meshletBoundsAddress = m_model->GetMeshletBoundsAddress(),
        .cullingParamsAddress = m_cullingParamsBuffer->GetDeviceAddress() + paramsOffset,
        .cullingOutputAddress = m_cullingOutputBuffer->GetDeviceAddress() + outputOffset,
        .time = m_totalTime,
        .totalMeshlets = m_model->GetTotalMeshlets(),
        .instanceID = 0,
        .materialID = 0,
        .cullingFlags = cullingFlags,
        ._pad = 0
    };
}

void Renderer::RecordRenderPasses(
    VkCommandBuffer cmd,
    uint32_t imageIndex,
    const MeshletPushConstants& pushConstants
    ) noexcept {

    const auto& swapchainImages = m_swapchain->GetImages();
    VkImage colorImage = swapchainImages[imageIndex].image;
    VkImageView colorView = swapchainImages[imageIndex].view;
    VkExtent2D extent = m_swapchain->GetExtent();

    // 1. Visibility Pass
    m_visibilityPass->Execute(cmd, VisibilityPassParams{
        .visibilityBuffer = *m_visibilityBuffer,
        .depthImage = m_swapchain->GetDepthImage(),
        .depthImageView = m_swapchain->GetDepthImageView(),
        .screenExtent = extent,
        .pushConstants = pushConstants,
        .gpuProfileCtx = m_tracyGpuCtx
    });

    // 2. Resolve Pass
    m_resolvePass->Execute(cmd, ResolvePassParams{
        .visibilityBuffer = *m_visibilityBuffer,
        .hdrColorBuffer = *m_hdrSceneColor,
        .modelViewProjection = pushConstants.modelViewProjection,
        .modelMatrix = pushConstants.modelMatrix,
        .screenExtent = extent,
        .globalVerticesAddress = pushConstants.vertexBufferAddress,
        .meshletsAddress = pushConstants.meshletBufferAddress,
        .meshletVerticesAddress = pushConstants.meshletVerticesAddress,
        .meshletTrianglesAddress = pushConstants.meshletTrianglesAddress,
        .debugMode = m_debugMode,
        .gpuProfileCtx = m_tracyGpuCtx
    });

    // 3. Blit Pass
    m_blitPass->Execute(cmd, BlitPassParams{
        .srcHdrColor = *m_hdrSceneColor,
        .dstSwapchainImage = colorImage,
        .dstExtent = extent,
        .filter = VK_FILTER_LINEAR,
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

    VPX_GPU_PROFILE_COLLECT(m_tracyGpuCtx, cmd)
}

void Renderer::HandleResize(uint32_t width, uint32_t height) noexcept {
    if (width == 0 || height == 0) return;

    if (m_context && m_context->GetDevice() != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_context->GetDevice());
    }

    m_swapchain->Recreate(width, height);
    VkExtent2D newExtent = m_swapchain->GetExtent();

    (void)m_visibilityBuffer->Resize(newExtent.width, newExtent.height);
    (void)m_hdrSceneColor->Resize(newExtent.width, newExtent.height);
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
