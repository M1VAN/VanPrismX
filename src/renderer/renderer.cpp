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
    , m_imguiLayer(std::move(other.m_imguiLayer))
    , m_tracyGpuCtx(other.m_tracyGpuCtx)
    , m_vertexBuffer(std::move(other.m_vertexBuffer))
    , m_meshletBuffer(std::move(other.m_meshletBuffer))
    , m_meshletVerticesBuffer(std::move(other.m_meshletVerticesBuffer))
    , m_meshletTrianglesBuffer(std::move(other.m_meshletTrianglesBuffer))
    , m_meshletBoundsBuffer(std::move(other.m_meshletBoundsBuffer))
    , m_cullingParamsBuffer(std::move(other.m_cullingParamsBuffer))
    , m_cullingOutputBuffer(std::move(other.m_cullingOutputBuffer))
    , m_totalMeshlets(other.m_totalMeshlets)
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
    other.m_totalMeshlets = 0;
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
        m_meshPipeline = std::move(other.m_meshPipeline);
        m_imguiLayer = std::move(other.m_imguiLayer);
        m_tracyGpuCtx = other.m_tracyGpuCtx;

        m_vertexBuffer = std::move(other.m_vertexBuffer);
        m_meshletBuffer = std::move(other.m_meshletBuffer);
        m_meshletVerticesBuffer = std::move(other.m_meshletVerticesBuffer);
        m_meshletTrianglesBuffer = std::move(other.m_meshletTrianglesBuffer);
        m_meshletBoundsBuffer = std::move(other.m_meshletBoundsBuffer);
        m_cullingParamsBuffer = std::move(other.m_cullingParamsBuffer);
        m_cullingOutputBuffer = std::move(other.m_cullingOutputBuffer);
        m_totalMeshlets = other.m_totalMeshlets;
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
        other.m_totalMeshlets = 0;
        other.m_visibleMeshlets = 0;
        other.m_freezeCullingView = false;
        other.m_totalTime = 0.0f;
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

    // 4. Initialize Meshlet Graphics Pipeline
    rhi::PipelineCreateInfo pipelineInfo{
        .context = m_context.get(),
        .meshShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "meshlet.mesh.spv",
        .fragmentShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "meshlet.frag.spv",
        .taskShaderPath = std::filesystem::path(VPX_SHADER_DIR) / "meshlet.task.spv",
        .colorFormat = m_swapchain->GetImageFormat(),
        .depthFormat = m_swapchain->GetDepthFormat(),
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .cullMode = VK_CULL_MODE_BACK_BIT, // Backface culling
        .polygonMode = VK_POLYGON_MODE_FILL,
        .depthTest = true, // 3D Depth test
        .depthWrite = true, // 3D Depth write
        .depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL, // Reverse-Z
        .pushConstantSize = sizeof(MeshletPushConstants), // 208 bytes
        .pushConstantStages = VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT // Mesh shader stage
    };

    auto pipelineResult = rhi::Pipeline::Create(pipelineInfo);
    if (!pipelineResult.has_value()) {
        VPX_LOG_FATAL(Render, "Failed to create Mesh Shader Pipeline: {}", rhi::PipelineErrorToString(pipelineResult.error()));
        return std::unexpected(RendererError::PipelineCreationFailed);
    }
    m_meshPipeline = std::move(pipelineResult.value());

    // 5. Generate Procedural Meshlets (UV Sphere)
        auto modelResult = assets::GltfLoader::LoadFromFile("src/assets/models/ABeautifulGame.gltf");
    MeshletData meshletData;
    if (modelResult.has_value()) {
        VPX_PROFILE_ZONE_COLOR("meshletData", ::vpx::profile_color::GpuMesh);
        const auto& model = modelResult.value();


        size_t totalVertices = 0;
        size_t totalIndices = 0;
        for (const auto& node : model.nodes) {
            if (node.meshIndex < 0 || static_cast<size_t>(node.meshIndex) >= model.meshes.size()) continue;
            const auto& mesh = model.meshes[node.meshIndex];
            for (const auto& prim : mesh.primitives) {
                totalVertices += prim.vertices.size();
                totalIndices += prim.indices.size();
            }
        }

        // Flatten all primitives across all scene nodes using their worldTransform
        std::vector<MeshVertex> allVertices;
        std::vector<uint32_t> allIndices;
        allVertices.reserve(totalVertices);
        allIndices.reserve(totalIndices);

        for (const auto& node : model.nodes) {
            // Compute normalMat once per node, not inside for loop, saves a lot of time
            glm::mat3 normalMat = glm::transpose(glm::inverse(glm::mat3(node.worldTransform)));
            if (node.meshIndex < 0 || static_cast<size_t>(node.meshIndex) >= model.meshes.size()) continue;

            const auto& mesh = model.meshes[node.meshIndex];
            for (const auto& prim : mesh.primitives) {
                uint32_t vertexOffset = static_cast<uint32_t>(allVertices.size());

                for (const auto& v: prim.vertices) {
                    MeshVertex transformed = v;
                    glm::vec4 worldPos = node.worldTransform * glm::vec4(v.position[0], v.position[1], v.position[2], 1.0f);
                    transformed.position[0] = worldPos.x;
                    transformed.position[1] = worldPos.y;
                    transformed.position[2] = worldPos.z;

                    glm::vec3 worldNorm = glm::normalize(normalMat * glm::vec3(v.normal[0], v.normal[1], v.normal[2]));
                    transformed.normal[0] = worldNorm.x;
                    transformed.normal[1] = worldNorm.y;
                    transformed.normal[2] = worldNorm.z;

                    allVertices.push_back(transformed);
                }

                for (uint32_t idx : prim.indices) {
                    allIndices.push_back(vertexOffset + idx);
                }
            }
        }

        if (!allVertices.empty() && !allIndices.empty()) {
            meshletData = MeshletBuilder::BuildMeshlets(allVertices, allIndices);
        } else {
            meshletData = MeshletBuilder::CreateSphereMesh(1.0f, 48, 24);
        }

        // Auto-frame Camera to model's exact bounding sphere
        glm::vec3 center(model.boundingSphereCenter[0], model.boundingSphereCenter[1], model.boundingSphereCenter[2]);
        float radius = std::max(model.boundingSphereRadius, 0.5f);
        m_camera.LookAt(center + glm::vec3(0.0f, radius * 0.5f, radius * 2.2f), center);
    }

    m_totalMeshlets = static_cast<uint32_t>(meshletData.meshlets.size());

    // Vertex Buffer (MeshVertex[])
    auto vBufRes = rhi::Buffer::Create({
        .context = m_context.get(),
        .size = meshletData.vertices.size() * sizeof(MeshVertex),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = "Meshlet_VertexBuffer"
    });
    m_vertexBuffer = std::move(vBufRes.value());
    m_vertexBuffer->Upload(meshletData.vertices.data(), meshletData.vertices.size() * sizeof(MeshVertex));

    // Meshlet Descriptors Buffer (Meshlet[])
    auto mBufRes = rhi::Buffer::Create({
        .context = m_context.get(),
        .size = meshletData.meshlets.size() * sizeof(Meshlet),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = "Meshlet_DescriptorBuffer"
    });
    m_meshletBuffer = std::move(mBufRes.value());
    m_meshletBuffer->Upload(meshletData.meshlets.data(), meshletData.meshlets.size() * sizeof(Meshlet));

    // Meshlet Vertices Indirection Buffer (uint32_t[])
    auto mvBufRes = rhi::Buffer::Create({
        .context = m_context.get(),
        .size = meshletData.meshletVertices.size() * sizeof(uint32_t),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = "Meshlet_VerticesIndexBuffer"
    });
    m_meshletVerticesBuffer = std::move(mvBufRes.value());
    m_meshletVerticesBuffer->Upload(meshletData.meshletVertices.data(), meshletData.meshletVertices.size() * sizeof(uint32_t));

    // Meshlet Triangles Micro-Index Buffer (uint8_t[])
    auto mtBufRes = rhi::Buffer::Create({
        .context = m_context.get(),
        .size = meshletData.meshletTriangles.size() * sizeof(uint8_t),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = "Meshlet_TrianglesMicroIndexBuffer"
    });
    m_meshletTrianglesBuffer = std::move(mtBufRes.value());
    m_meshletTrianglesBuffer->Upload(meshletData.meshletTriangles.data(), meshletData.meshletTriangles.size() * sizeof(uint8_t));

    // Meshlet Bounds Buffer (MeshletBounds[])
    auto mbBufRes = rhi::Buffer::Create({
        .context = m_context.get(),
        .size = meshletData.bounds.size() * sizeof(MeshletBounds),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = "Meshlet_BoundsBuffer"
    });
    m_meshletBoundsBuffer = std::move(mbBufRes.value());
    m_meshletBoundsBuffer->Upload(meshletData.bounds.data(), meshletData.bounds.size() * sizeof(MeshletBounds));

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

    // Query the active frame slot (0 or 1 for k_MaxFramesInFlight = 2)
    uint32_t currentFrameIndex = m_frameManager->GetCurrentFrameIndex();

    // CPU readback of previous frame's counter (guaranteed finished via timeline semaphore)
    const auto* mappedOutputs = reinterpret_cast<const uint32_t*>(m_cullingOutputBuffer->GetMappedData());
    if (mappedOutputs) {
        m_visibleMeshlets = mappedOutputs[(currentFrameIndex * 64) / sizeof(uint32_t)];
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

    // Live Camera Update (Processes mouse/keyboard, isolated from ImGui)
    float deltaTime = m_frameTimeMs * 0.001f;
    if (m_window) {
        m_camera.Update(*m_window, deltaTime);
    }

    // 1. Prepare Camera Telemetry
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

    // Prepare Culling Telemetry & Controls
    ui::CullingDiagnosticsInfo cullingInfo{
        .totalMeshlets = m_totalMeshlets,
        .visibleMeshlets = m_visibleMeshlets,
        .enableFrustum = m_enableFrustumCulling,
        .enableCone = m_enableConeCulling,
        .freezeCullingView = m_freezeCullingView
    };

    // Begin UI Frame & Draw Diagnostics
    m_imguiLayer->BeginFrame();
    const auto& gpuInfo = m_context->GetGpuInfo();
    double vramGB = static_cast<double>(gpuInfo.vramBytes) / (1024.0 * 1024.0 * 1024.0);
    m_imguiLayer->DrawDiagnostics(m_frameTimeMs, m_fps, vramGB, gpuInfo.name, &camInfo, &cullingInfo);
    m_imguiLayer->EndFrame();

    // Apply User Culling Changes back to Renderer
    m_enableFrustumCulling = cullingInfo.enableFrustum;
    m_enableConeCulling = cullingInfo.enableCone;
    m_freezeCullingView = cullingInfo.freezeCullingView;

    // Apply User Changes back to Camera
    CameraMode selectedMode = (camInfo.mode == 0) ? CameraMode::Orbit : CameraMode::Fly;
    if (selectedMode != m_camera.GetMode()) {
        m_camera.SetMode(selectedMode);
    }
    m_camera.SetMoveSpeed(camInfo.moveSpeed);
    m_camera.SetSensitivity(camInfo.mouseSensitivity);

    if (camInfo.requestReset) {
        m_camera.LookAt(glm::vec3(0.0f, 1.5f, 3.5f), glm::vec3(0.0f, 0.0f, 0.0f));
    }

    // 3. Pre-Render Barriers
    VkImageMemoryBarrier2 preBarriers[2] = {
        // Color Barrier
        {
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
        },
        // Depth Barrier
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            .srcAccessMask = 0,
            .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .image = m_swapchain->GetDepthImage(),
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1
            }
        }
    }; // End of preBarriers

    VkDependencyInfo preDependencyInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 2,
        .pImageMemoryBarriers = preBarriers
    };
    vkCmdPipelineBarrier2(cmd, &preDependencyInfo);

    // Dynamic Rendering Attachments
    VkRenderingAttachmentInfo colorAttachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = colorView,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = m_clearColor
    };

    VkRenderingAttachmentInfo depthAttachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = m_swapchain->GetDepthImageView(),
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .clearValue = {
            .depthStencil = {
                .depth = 0.0f,
                .stencil = 0
            }
        }
    };

    VkRenderingInfo renderingInfo{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = { .offset = {0, 0}, .extent = extent },
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &colorAttachment,
        .pDepthAttachment = &depthAttachment
    };

    // Extract Frustum Planes on CPU (once per frame)
    glm::mat4 vp = m_camera.GetViewProjectionMatrix();
    glm::vec4 row0 = glm::vec4(vp[0][0], vp[1][0], vp[2][0], vp[3][0]);
    glm::vec4 row1 = glm::vec4(vp[0][1], vp[1][1], vp[2][1], vp[3][1]);
    glm::vec4 row2 = glm::vec4(vp[0][2], vp[1][2], vp[2][2], vp[3][2]);
    glm::vec4 row3 = glm::vec4(vp[0][3], vp[1][3], vp[2][3], vp[3][3]);

    GpuCullingParams currentParams{};
    currentParams.frustumPlanes[0] = row3 + row0; // Left:   w + x >= 0
    currentParams.frustumPlanes[1] = row3 - row0; // Right:  w - x >= 0
    currentParams.frustumPlanes[2] = row3 + row1; // Bottom: w + y >= 0
    currentParams.frustumPlanes[3] = row3 - row1; // Top:    w - y >= 0
    currentParams.frustumPlanes[4] = row3 - row2; // Near:   w - z >= 0 (Reverse-Z)
    currentParams.frustumPlanes[5] = row2;        // Far:    z >= 0     (Reverse-Z)
    for (int i = 0; i < 6; ++i) {
        float len = glm::length(glm::vec3(currentParams.frustumPlanes[i]));
        currentParams.frustumPlanes[i] /= (len > 0.0f) ? len : 1.0f;
    }
    currentParams.cameraPos = glm::vec4(m_camera.GetPosition(), 1.0f);

    // Freeze Frustum handing
    if (!m_freezeCullingView) {
        m_frozenCullingParams = currentParams;
    }

    // Upload culling params to current frame slot
    size_t paramsOffset = currentFrameIndex * sizeof(GpuCullingParams);
    m_cullingParamsBuffer->Upload(&m_frozenCullingParams, sizeof(GpuCullingParams), paramsOffset);

    // Clear GPU atomic counter for current frame slot
    size_t outputOffset = currentFrameIndex * 64;
    vkCmdFillBuffer(cmd, m_cullingOutputBuffer->GetHandle(), outputOffset, sizeof(uint32_t), 0);

    // Synchronization2 Barrier (TRANSFER_WRITE | HOST_WRITE -> TASK_SHADER SHADER_STORAGE_READ | SHADER_STORAGE_WRITE)
    VkMemoryBarrier2 cullingBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    };
    VkDependencyInfo cullingDependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &cullingBarrier
    };
    vkCmdPipelineBarrier2(cmd, &cullingDependency);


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

        m_totalTime += m_frameTimeMs * 0.001f;

        // World transform (Stationary identity so we can orbit around the object, or keep it rotating)
        glm::mat4 model = glm::mat4(1.0f);

        // Compute MVP directly from our interactive Camera
        glm::mat4 mvp = m_camera.GetViewProjectionMatrix() * model;

        uint32_t cullingFlags = 0;
        if (m_enableFrustumCulling) cullingFlags |= (1u << 0);
        if (m_enableConeCulling)    cullingFlags |= (1u << 1);
        if (m_freezeCullingView)    cullingFlags |= (1u << 2);

        VkDeviceAddress paramsAddress = m_cullingParamsBuffer->GetDeviceAddress() + paramsOffset;
        VkDeviceAddress outputAddress = m_cullingOutputBuffer->GetDeviceAddress() + outputOffset;

        // 3. Push 208-byte Constants (Matrices + BDA Pointers + Metadata)
        MeshletPushConstants pushConstants{
            .modelViewProjection = mvp,
            .modelMatrix = model,
            .vertexBufferAddress = m_vertexBuffer->GetDeviceAddress(),
            .meshletBufferAddress = m_meshletBuffer->GetDeviceAddress(),
            .meshletVerticesAddress = m_meshletVerticesBuffer->GetDeviceAddress(),
            .meshletTrianglesAddress = m_meshletTrianglesBuffer->GetDeviceAddress(),
            .meshletBoundsAddress = m_meshletBoundsBuffer->GetDeviceAddress(),
            .cullingParamsAddress = paramsAddress,
            .cullingOutputAddress = outputAddress,
            .time = m_totalTime,
            .totalMeshlets = m_totalMeshlets,
            .instanceID = 0,
            .materialID = 0,
            .cullingFlags = cullingFlags,
            ._pad = 0
        };

        vkCmdPushConstants(
            cmd,
            m_meshPipeline->GetLayout(),
            VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT,
            0,
            sizeof(pushConstants),
            &pushConstants
        );

        // 4. Dispatch Task Workgroups (Each workgroup processes 32 meshlets in 1 warp)
        uint32_t taskGroupCount = (m_totalMeshlets + 31) / 32;
        vkCmdDrawMeshTasksEXT(cmd, taskGroupCount, 1, 1);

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
    m_resized = true;
    if (width > 0 && height > 0) {
        m_camera.SetAspect(static_cast<float>(width) / static_cast<float>(height));
    }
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
    m_vertexBuffer.reset();
    m_meshletBuffer.reset();
    m_meshletVerticesBuffer.reset();
    m_meshletTrianglesBuffer.reset();
    m_meshletBoundsBuffer.reset();
    m_cullingParamsBuffer.reset();
    m_cullingOutputBuffer.reset();
    m_totalMeshlets = 0;
    m_visibleMeshlets = 0;

    // 4. Destroy Graphics Pipeline (frees VkPipeline and VkPipelineLayout)
    m_meshPipeline.reset();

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

} // End of namespace vpx::renderer
