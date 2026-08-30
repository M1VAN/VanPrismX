#include "renderer.h"
#include "core/profiler.h"
#include "rhi/vulkan/tracy_gpu.h"

#include "core/logging.h"

namespace vpx::renderer {

std::string_view RendererErrorToString(RendererError error) noexcept {
    switch (error) {
        case RendererError::InvalidWindow: return "Invalid Window Pointer Provided";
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
    , m_meshPipeline(std::move(other.m_meshPipeline))
    , m_vertexBuffer(std::move(other.m_vertexBuffer))
    , m_imguiLayer(std::move(other.m_imguiLayer))
    , m_tracyGpuCtx(other.m_tracyGpuCtx)
    , m_clearColor(other.m_clearColor)
    , m_resized(other.m_resized) {

    other.m_window = nullptr;
    other.m_tracyGpuCtx = nullptr;
    other.m_resized = false;
}

Renderer& Renderer::operator=(Renderer&& other) noexcept {
    if (this != &other) {
        Shutdown();

        m_window = other.m_window;
        m_context = std::move(other.m_context);
        m_swapchain = std::move(other.m_swapchain);
        m_frameManager = std::move(other.m_frameManager);
        m_meshPipeline = std::move(other.m_meshPipeline);
        m_vertexBuffer = std::move(other.m_vertexBuffer);
        m_imguiLayer = std::move(other.m_imguiLayer);
        m_tracyGpuCtx = other.m_tracyGpuCtx;
        m_clearColor = other.m_clearColor;
        m_resized = other.m_resized;

        other.m_window = nullptr;
        other.m_tracyGpuCtx = nullptr;
        other.m_resized = false;
    }
    return *this;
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

    // 4. Initialize Mesh Shader Graphics Pipeline
    rhi::PipelineCreateInfo pipelineInfo{
        .context = m_context.get(),
        .meshShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "triangle.mesh.spv",
        .fragmentShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "triangle.frag.spv",
        .colorFormat = m_swapchain->GetImageFormat(),
        .depthFormat = m_swapchain->GetDepthFormat(),
        .cullMode = VK_CULL_MODE_NONE,
        .pushConstantSize = sizeof(MeshPushConstants), // 8 bytes for BDA
        .pushConstantStages = VK_SHADER_STAGE_MESH_BIT_EXT // Mesh shader stage
    };

    auto pipelineResult = rhi::Pipeline::Create(pipelineInfo);
    if (!pipelineResult.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create Mesh Shader Pipeline: {}", rhi::PipelineErrorToString(pipelineResult.error()));
        return std::unexpected(RendererError::PipelineCreationFailed);
    }
    m_meshPipeline = std::move(pipelineResult.value());

    // Create GPU Vertex Buffer with Buffer Device Address (BDA)
    Vertex vertices[3] = {
        { .position = {  0.0f, -0.5f, 0.0f, 1.0f }, .color = { 1.0f, 0.0f, 0.0f, 1.0f } }, // Top Red
        { .position = {  0.5f,  0.5f, 0.0f, 1.0f }, .color = { 0.0f, 1.0f, 0.0f, 1.0f } }, // Bottom Right Green
        { .position = { -0.5f,  0.5f, 0.0f, 1.0f }, .color = { 0.0f, 0.0f, 1.0f, 1.0f } }  // Bottom Left Blue
    };

    rhi::BufferCreateInfo vertexBufferInfo{
        .context = m_context.get(),
        .size = sizeof(vertices),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = "TriangleVertexBuffer"
    };

    auto bufferResult = rhi::Buffer::Create(vertexBufferInfo);
    if (!bufferResult.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create Triangle Vertex Buffer: {}", rhi::BufferErrorToString(bufferResult.error()));
        return std::unexpected(RendererError::PipelineCreationFailed);
    }
    m_vertexBuffer = std::move(bufferResult.value());
    m_vertexBuffer->Upload(vertices, sizeof(vertices));

    // 5. Initialize Dear ImGui UI Layer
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

    // Zero-Size Minimization Check
    if (m_window->IsMinimized() || m_window->GetFramebufferWidth() == 0 || m_window->GetFramebufferHeight() == 0) {
        return false; // Frame skipped cleanly while minimized
    }

    // Handle Pending Resize
    if (m_resized) {
        m_swapchain->Recreate(m_window->GetFramebufferWidth(), m_window->GetFramebufferHeight());
        m_resized = false;
    }

    // 1. Begin Frame (CPU Timeline Semaphore Wait & Command Pool Reset)
    auto beginResult = m_frameManager->BeginFrame();
    if (!beginResult.has_value()) {
        VPX_LOG_ERROR(Render, "BeginFrame failed: {}", rhi::FrameErrorToString(beginResult.error()));
        return std::unexpected(RendererError::FrameBeginFailed);
    }

    auto& currentFrame = m_frameManager->GetCurrentFrame();
    VkCommandBuffer cmd = currentFrame.mainCommandBuffer;

    // 2. Acquire Next Swapchain Image
    uint32_t imageIndex = 0;
    VkResult acquireRes = m_swapchain->AcquireNextImage(currentFrame.imageAvailableSemaphore, &imageIndex);

    if (acquireRes == VK_ERROR_OUT_OF_DATE_KHR) {
        m_swapchain->Recreate(m_window->GetFramebufferWidth(), m_window->GetFramebufferHeight());
        return false; // Frame skipped during swapchain recreation
    } else if (acquireRes != VK_SUCCESS && acquireRes != VK_SUBOPTIMAL_KHR) {
        VPX_LOG_ERROR(Render, "Failed to acquire swapchain image");
        return std::unexpected(RendererError::SwapchainCreationFailed);
    }

    const auto& swapchainImages = m_swapchain->GetImages();
    VkImage colorImage = swapchainImages[imageIndex].image;
    VkImageView colorView = swapchainImages[imageIndex].view;
    VkExtent2D extent = m_swapchain->GetExtent();

    auto currentTime = std::chrono::high_resolution_clock::now();
    if (m_lastFrameTime.time_since_epoch().count() > 0) {
        m_frameTimeMs = std::chrono::duration<float, std::milli>(currentTime - m_lastFrameTime).count();
        m_fps = 1000.0f / (m_frameTimeMs > 0.0f ? m_frameTimeMs : 1.0f);
    }
    m_lastFrameTime = currentTime;

    // Begin UI Frame & Draw Diagnostics
    m_imguiLayer->BeginFrame();
    const auto& gpuInfo = m_context->GetGpuInfo();
    double vramGB = static_cast<double>(gpuInfo.vramBytes) / (1024.0 * 1024.0 * 1024.0);
    m_imguiLayer->DrawDiagnostics(m_frameTimeMs, m_fps, vramGB, gpuInfo.name);
    m_imguiLayer->EndFrame();

    // 3. Pre-Render Barrier (Synchronizations2): UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL
    VkImageMemoryBarrier2 preRenderBarrirer{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
        .srcAccessMask = 0,
        .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .image = colorImage,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1
        }
    };

    VkDependencyInfo preDependencyInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &preRenderBarrirer
    };

    vkCmdPipelineBarrier2(cmd, &preDependencyInfo);

    // 4. Begin Dynamic Rendering (Vulkan 1.3)
    VkRenderingAttachmentInfo colorAttachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = colorView,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = m_clearColor
    };

    VkRenderingInfo renderingInfo{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = { .offset = {0, 0}, .extent = extent },
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &colorAttachment
    };

    vkCmdBeginRendering(cmd, &renderingInfo);
    {
        VPX_GPU_PROFILE_ZONE(m_tracyGpuCtx, cmd, "Meshlet Triangle Rasterization")
        // 1. Bind Mesh Shader Graphics Pipeline
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_meshPipeline->GetHandle());

        // 2. Set Dynamic Viewport & Scissor
        VkViewport viewport{
            .x = 0.0f,
            .y = 0.0f,
            .width = static_cast<float>(extent.width),
            .height = static_cast<float>(extent.height),
            .minDepth = 0.0f,
            .maxDepth = 1.0f
        };
        VkRect2D scissor{
            .offset = {0, 0},
            .extent = extent
        };
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);

        // 3. Push 64-bit Buffer Device Address to Shader
        MeshPushConstants pushConstants{
            .vertexBufferAddress = m_vertexBuffer->GetDeviceAddress()
        };
        vkCmdPushConstants(
            cmd,
            m_meshPipeline->GetLayout(),
            VK_SHADER_STAGE_MESH_BIT_EXT,
            0,
            sizeof(pushConstants),
            &pushConstants
        );

        // 4. Issue Mesh Task Draw Command (1 Meshlet workgroup generates our RGB triangle)
        vkCmdDrawMeshTasksEXT(cmd, 1, 1, 1);

        // 5. Render ImGui UI
        m_imguiLayer->Render(cmd);
    }
    vkCmdEndRendering(cmd);

    // Collect GPU queries for Tracy
    VPX_GPU_PROFILE_COLLECT(m_tracyGpuCtx, cmd)

    // 5. Post-Render Barrier (Synchronization2): COLOR_ATTACHMENT_OPTIMAL -> PRESENT_SRC_KHR
    VkImageMemoryBarrier2 postRenderBarrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
        .dstAccessMask = 0,
        .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        .image = colorImage,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1
        }
    };

    VkDependencyInfo postDependencyInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &postRenderBarrier
    };

    vkCmdPipelineBarrier2(cmd, &postDependencyInfo);

    // 6. Submit Frame to Graphics Queue (passing per-image presentation semaphore)
    VkSemaphore renderFinishedSemaphore = m_swapchain->GetRenderFinishedSemaphore(imageIndex);
    VkResult submitRes = m_frameManager->SubmitFrame(m_context->GetGraphicsQueue(), renderFinishedSemaphore);
    if (submitRes != VK_SUCCESS) {
        VPX_LOG_ERROR(Render, "Failed to submit frame to graphics queue");
        return std::unexpected(RendererError::SubmitFailed);
    }

    // 7. Present Frame to Swapchain Surface
    VkResult presentRes = m_swapchain->QueuePresent(m_context->GetPresentQueue(), imageIndex);

    if (presentRes == VK_ERROR_OUT_OF_DATE_KHR || presentRes == VK_SUBOPTIMAL_KHR) {
        m_swapchain->Recreate(m_window->GetFramebufferWidth(), m_window->GetFramebufferHeight());
    }

    VPX_PROFILE_FRAME_END();
    return true; // Frame successfully rendered
}

void Renderer::OnResize(uint32_t width, uint32_t height) noexcept {
    (void)width; (void)height;
    m_resized = true;
}

void Renderer::Shutdown() noexcept {
    if (m_context) {
        // 1. Wait for GPU to finish all in-flight work first
        vkDeviceWaitIdle(m_context->GetDevice());
    }

    if (m_tracyGpuCtx) {
        rhi::DestroyGpuProfilerContext(m_tracyGpuCtx);
        m_tracyGpuCtx = nullptr;
    }

    m_vertexBuffer.reset();
    m_meshPipeline.reset();
    m_imguiLayer.reset();
    m_frameManager.reset();
    m_swapchain.reset();
    m_context.reset();
    m_window = nullptr;

    VPX_LOG_INFO(Render, "Renderer shut down successfully");
}

} // End of namespace vpx::renderer
