#include "ui/imgui_layer.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "core/platform/window.h"
#include "rhi/vulkan/context.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/swapchain.h"
#include "rhi/vulkan/vk_check.h"

#include <volk.h>
#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_vulkan.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>

namespace vpx::ui {

std::string_view UiErrorToString(UiError error) noexcept {
    switch (error) {
        case UiError::InvalidContextOrWindow: return "Invalid Context or Window Provided";
        case UiError::DescriptorPoolCreationFailed: return "VKDescriptorPool Creation Failed for ImGui";
        case UiError::BackendInitFailed: return "ImGui Vulkan/GLFW Backend Initialization Failed";
    }
    return "Unknown UI Error";
}

ImGuiLayer::ImGuiLayer(PrivateToken) noexcept {}

ImGuiLayer::ImGuiLayer(ImGuiLayer&& other) noexcept
    : m_context(other.m_context)
    , m_descriptorPool(other.m_descriptorPool)
    , m_viewportsEnabled(other.m_viewportsEnabled)
    , m_contextCreated(other.m_contextCreated)
    , m_glfwInitialized(other.m_glfwInitialized)
    , m_vulkanInitialized(other.m_vulkanInitialized) {

    other.m_context = nullptr;
    other.m_descriptorPool = VK_NULL_HANDLE;
    other.m_viewportsEnabled = false;
    other.m_contextCreated = false;
    other.m_glfwInitialized = false;
    other.m_vulkanInitialized = false;
}

ImGuiLayer& ImGuiLayer::operator=(ImGuiLayer&& other) noexcept {
    if (this != &other) {
        Shutdown();

        m_context = other.m_context;
        m_descriptorPool = other.m_descriptorPool;
        m_viewportsEnabled = other.m_viewportsEnabled;
        m_contextCreated = other.m_contextCreated;
        m_glfwInitialized = other.m_glfwInitialized;
        m_vulkanInitialized = other.m_vulkanInitialized;

        other.m_context = nullptr;
        other.m_descriptorPool = VK_NULL_HANDLE;
        other.m_viewportsEnabled = false;
        other.m_contextCreated = false;
        other.m_glfwInitialized = false;
        other.m_vulkanInitialized = false;
    }
    return *this;
}

std::expected<void, UiError> ImGuiLayer::CreateDescriptorPool() noexcept {
    VkDescriptorPoolSize poolSizes[] = {
        { VK_DESCRIPTOR_TYPE_SAMPLER, 100 },
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 100 },
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 100 },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 100 },
        { VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 100 },
        { VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 100 },
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 100 },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 100 },
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 100 },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 100 },
        { VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 100 }
    };

    VkDescriptorPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        .maxSets = 1000,
        .poolSizeCount = static_cast<uint32_t>(std::size(poolSizes)),
        .pPoolSizes = poolSizes
    };

    VkResult res = vkCreateDescriptorPool(m_context->GetDevice(), &poolInfo, nullptr, &m_descriptorPool);
    VPX_VK_CHECK(res, "vkCreateDescriptorPool (ImGui)");
    if (res != VK_SUCCESS) {
        return std::unexpected(UiError::DescriptorPoolCreationFailed);
    }
    rhi::SetDebugObjectName(m_context->GetDevice(), VK_OBJECT_TYPE_DESCRIPTOR_POOL, m_descriptorPool, "ImGui_DescriptorPool");
    return {};
}

void ImGuiLayer::ApplyModernDarkTheme() noexcept {
    ImGuiStyle& style = ImGui::GetStyle();

    // Geometry & Padding
    style.WindowRounding = 6.0f;
    style.FrameRounding = 4.0f;
    style.PopupRounding = 4.0f;
    style.GrabRounding = 3.0f;
    style.TabRounding = 4.0f;
    style.WindowPadding = ImVec2(10.0f, 10.0f);
    style.FramePadding = ImVec2(6.0f, 4.0f);
    style.ItemSpacing = ImVec2(8.0f, 6.0f);

    // Modern Charcoal & Slate Palette
    ImVec4* colors = style.Colors;
    colors[ImGuiCol_WindowBg]             = ImVec4(0.10f, 0.10f, 0.13f, 0.95f);
    colors[ImGuiCol_Header]               = ImVec4(0.20f, 0.22f, 0.28f, 1.00f);
    colors[ImGuiCol_HeaderHovered]        = ImVec4(0.26f, 0.28f, 0.36f, 1.00f);
    colors[ImGuiCol_HeaderActive]         = ImVec4(0.32f, 0.34f, 0.44f, 1.00f);
    colors[ImGuiCol_Button]               = ImVec4(0.18f, 0.20f, 0.26f, 1.00f);
    colors[ImGuiCol_ButtonHovered]        = ImVec4(0.24f, 0.27f, 0.35f, 1.00f);
    colors[ImGuiCol_ButtonActive]         = ImVec4(0.30f, 0.34f, 0.44f, 1.00f);
    colors[ImGuiCol_FrameBg]              = ImVec4(0.15f, 0.16f, 0.20f, 1.00f);
    colors[ImGuiCol_FrameBgHovered]       = ImVec4(0.20f, 0.22f, 0.28f, 1.00f);
    colors[ImGuiCol_FrameBgActive]        = ImVec4(0.25f, 0.28f, 0.36f, 1.00f);
    colors[ImGuiCol_TitleBg]              = ImVec4(0.08f, 0.08f, 0.10f, 1.00f);
    colors[ImGuiCol_TitleBgActive]        = ImVec4(0.12f, 0.12f, 0.16f, 1.00f);
    colors[ImGuiCol_CheckMark]            = ImVec4(0.38f, 0.72f, 1.00f, 1.00f);
    colors[ImGuiCol_SliderGrab]           = ImVec4(0.38f, 0.72f, 1.00f, 1.00f);
    colors[ImGuiCol_SliderGrabActive]     = ImVec4(0.48f, 0.82f, 1.00f, 1.00f);
}

std::expected<std::unique_ptr<ImGuiLayer>, UiError>
ImGuiLayer::Create(const UiCreateInfo& info) noexcept {
    if (!info.window || !info.context || !info.swapchain) {
        VPX_LOG_ERROR(UI, "ImGuiLayer::Create failed: Null parameters provided");
        return std::unexpected(UiError::InvalidContextOrWindow);
    }

    auto layer = std::make_unique<ImGuiLayer>(PrivateToken{});
    auto result = layer->InitInternal(info);
    if (!result.has_value()) {
        return std::unexpected(result.error());
    }

    return layer;
}

std::expected<void, UiError> ImGuiLayer::InitInternal(const UiCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("ImGuiLayer::InitInternal", ::vpx::profile_color::k_Pipeline);
    m_context = info.context;
    m_viewportsEnabled = info.enableViewports;

    // 1. Create Descriptor Pool
    if (auto poolRes = CreateDescriptorPool(); !poolRes.has_value()) {
        return std::unexpected(poolRes.error());
    }

    // 2. Setup Dear ImGui Context
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    m_contextCreated = true;
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

    if (info.enableDocking) {
        io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    }

    if (info.enableViewports) {
        io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;
    }

    std::filesystem::path fontPath = std::filesystem::path(VPX_IMGUI_DIR) / "misc" / "fonts" / "Roboto-Medium.ttf";
    if (std::filesystem::exists(fontPath)) {
        io.Fonts->AddFontFromFileTTF(fontPath.string().c_str(), 16.0f); // 👈 16px smooth TrueType
    } else {
        io.Fonts->AddFontDefault();
    }


    if (info.enableDarkTheme) {
        ApplyModernDarkTheme();
    } else {
        ImGui::StyleColorsLight();
    }

    // 3. Initialize GLFW Backend
    if (!ImGui_ImplGlfw_InitForVulkan(static_cast<GLFWwindow*>(info.window->GetNativeHandle()), true)) {
        VPX_LOG_ERROR(UI, "ImGui_ImplGlfw_InitForVulkan failed");
        return std::unexpected(UiError::BackendInitFailed);
    }
    m_glfwInitialized = true;

    // 4. Initialize Vulkan Dynamic Rendering Backend
    VkFormat colorFormat = info.swapchain->GetImageFormat();
    VkFormat depthFormat = info.swapchain->GetDepthFormat();

    VkPipelineRenderingCreateInfo pipelineRenderingInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &colorFormat,
        .depthAttachmentFormat = depthFormat
    };

    ImGui_ImplVulkan_InitInfo initInfo{};
    initInfo.Instance = m_context->GetInstance();
    initInfo.PhysicalDevice = m_context->GetPhysicalDevice();
    initInfo.Device = m_context->GetDevice();
    initInfo.QueueFamily = m_context->GetQueueFamilies().graphics.value();
    initInfo.Queue = m_context->GetGraphicsQueue();
    initInfo.DescriptorPool = m_descriptorPool;
    initInfo.MinImageCount = info.swapchain->GetImageCount();
    initInfo.ImageCount = info.swapchain->GetImageCount();
    initInfo.UseDynamicRendering = true;
    initInfo.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    initInfo.PipelineInfoMain.PipelineRenderingCreateInfo = pipelineRenderingInfo;

    if (!ImGui_ImplVulkan_LoadFunctions(
        VK_API_VERSION_1_3,
        [](const char* functionName, void* customUserData) {
        auto* instance = static_cast<VkInstance>(customUserData);
        return vkGetInstanceProcAddr(instance, functionName);
    }, m_context->GetInstance())) {
        VPX_LOG_ERROR(UI, "ImGui_ImplVulkan_LoadFunctions failed");
        return std::unexpected(UiError::BackendInitFailed);
    }

    if (!ImGui_ImplVulkan_Init(&initInfo)) {
        VPX_LOG_ERROR(UI, "ImGui_ImplVulkan_Init failed");
        return std::unexpected(UiError::BackendInitFailed);
    }
    m_vulkanInitialized = true;

    VPX_LOG_INFO(UI, "Dear ImGui initialized successfully [Dynamic Rendering, Docking; {}, Viewports: {}]", info.enableDocking, info.enableViewports);
    return {};
}

void ImGuiLayer::BeginFrame() noexcept {
    VPX_PROFILE_ZONE_COLOR("ImGuiLayer::BeginFrame", ::vpx::profile_color::k_Renderer);
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
}

void ImGuiLayer::EndFrame() noexcept {
    VPX_PROFILE_ZONE_COLOR("ImGuiLayer::EndFrame", ::vpx::profile_color::k_Renderer);
    ImGui::Render();
}

void ImGuiLayer::Render(VkCommandBuffer cmd) noexcept {
    VPX_PROFILE_ZONE_COLOR("ImGuiLayer::Render", ::vpx::profile_color::k_Renderer);
    ImDrawData* drawData = ImGui::GetDrawData();
    if (drawData) {
        ImGui_ImplVulkan_RenderDrawData(drawData, cmd);
    }
}

void ImGuiLayer::UpdatePlatformWindows() noexcept {
    if (m_viewportsEnabled) {
        ImGuiIO& io = ImGui::GetIO();
        if (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) {
            ImGui::UpdatePlatformWindows();
            ImGui::RenderPlatformWindowsDefault();
        }
    }
}

bool ImGuiLayer::WantCaptureMouse() const noexcept {
    return m_contextCreated && ImGui::GetIO().WantCaptureMouse;
}

bool ImGuiLayer::WantCaptureKeyboard() const noexcept {
    return m_contextCreated && ImGui::GetIO().WantCaptureKeyboard;
}

float ImGuiLayer::GetMouseWheelDelta() const noexcept {
    return m_contextCreated ? ImGui::GetIO().MouseWheel : 0.0f;
}

namespace {

void DrawPerformanceSection(std::string_view gpuName, double vramGB, float smoothedMs, float smoothedFps) noexcept {
    ImGui::TextColored(ImVec4(0.38f, 0.72f, 1.0f, 1.0f), "VanPrismX Engine v0.1.0");
    ImGui::Separator();
    ImGui::Text("GPU: %.*s", static_cast<int>(gpuName.size()), gpuName.data());
    ImGui::Text("VRAM: %.2f GB", vramGB);
    ImGui::Separator();
    ImGui::Text("Frame Time: %.2f ms", smoothedMs);
    ImGui::Text("FPS: %.1f", smoothedFps);
}

void DrawRenderControlsSection(RenderDiagnosticsInfo& renderInfo) noexcept {
    ImGui::Separator();
    ImGui::TextColored(ImVec4(0.38f, 0.72f, 1.0f, 1.0f), "PBR & Post-Process");
    const char* debugModes[] = {
        "PBR Shaded",
        "Meshlet Clusters",
        "World Normals",
        "Barycentrics",
        "Base Albedo",
        "ORM (AO/Rough/Metal)",
        "Mip-LOD Heatmap",
        "Tangent Frame",
        "White Furnace",
        "Hi-Z Mip Preview",
        "Hi-Z Two-Phase (Green=P1, Magenta=P2)",
        "RT Sun Shadow Mask",
        "RTGI HitT & Bounce Normal",
        "SHaRC Spatial Hash Grid",
        "(Phase 2.7c) SVGF Raw vs Denoised",
        "RT MASK Proceed() Heatmap",
        "ReSTIR DI Duplication Map"
    };
    int currentDebug = static_cast<int>(renderInfo.debugMode);
    if (ImGui::Combo("Debug Mode", &currentDebug, debugModes, static_cast<int>(std::size(debugModes)))) {
        renderInfo.debugMode = static_cast<uint32_t>(currentDebug);
    }

    if (renderInfo.debugMode == 9u && renderInfo.hizMipCount > 0u) {
        const int maxMip = static_cast<int>(renderInfo.hizMipCount - 1u);
        if (renderInfo.hizMipPreview < 0) {
            renderInfo.hizMipPreview = 0;
        } else if (renderInfo.hizMipPreview > maxMip) {
            renderInfo.hizMipPreview = maxMip;
        }
        ImGui::SliderInt("Hi-Z Preview Mip", &renderInfo.hizMipPreview, 0, maxMip);
    } else {
        renderInfo.hizMipPreview = -1;
    }

    const char* toneMappers[] = { "Khronos PBR Neutral", "AgX", "ACES" };
    int currentToneMap = static_cast<int>(renderInfo.toneMapMode);
    if (ImGui::Combo("Tone Mapper", &currentToneMap, toneMappers, static_cast<int>(std::size(toneMappers)))) {
        renderInfo.toneMapMode = static_cast<uint32_t>(currentToneMap);
    }

    ImGui::SliderFloat("Exposure (EV)", &renderInfo.exposureEV, -4.0f, 4.0f, "%.2f EV");
    if (ImGui::Button("Reset Exposure")) {
        renderInfo.exposureEV = 0.0f;
    }
}

void DrawCullingSection(CullingDiagnosticsInfo& cullingInfo) noexcept {
    ImGui::Separator();
    ImGui::TextColored(ImVec4(0.38f, 0.72f, 1.0f, 1.0f), "GPU Meshlet Culling");

    const uint32_t total = cullingInfo.totalMeshlets;
    const uint32_t visible = cullingInfo.visibleMeshlets;
    const uint32_t culled = (total >= visible) ? (total - visible) : 0u;
    const float cullPercent = (total > 0u)
        ? (static_cast<float>(culled) / static_cast<float>(total) * 100.0f)
        : 0.0f;
    const float visibleRatio = (total > 0u)
        ? std::clamp(static_cast<float>(visible) / static_cast<float>(total), 0.0f, 1.0f)
        : 0.0f;

    ImGui::Text("Total Meshlets:    %u", total);
    ImGui::Text("Frustum Culled:    %u", cullingInfo.frustumCulled);
    ImGui::Text("Cone Culled:       %u", cullingInfo.coneCulled);
    ImGui::Text("Phase 1 Occluded:  %u", cullingInfo.phase1Occluded);
    ImGui::Text("Phase 1 Visible:   %u", cullingInfo.phase1Visible);
    ImGui::Text("Phase 2 Rescued:   %u", cullingInfo.phase2Rescued);
    ImGui::Text("Final Visible:     %u (%.1f%% culled)", visible, cullPercent);
    if (cullingInfo.hizWidth > 0u && cullingInfo.hizHeight > 0u) {
        ImGui::Text("Hi-Z Pyramid:      %ux%u (%u mips, hist: %s)",
                    cullingInfo.hizWidth, cullingInfo.hizHeight, cullingInfo.hizMipCount,
                    cullingInfo.historyValid ? "ON" : "OFF");
    }

    char overlay[32];
    std::snprintf(overlay, sizeof(overlay), "%.1f%% visible", visibleRatio * 100.0f);
    ImGui::ProgressBar(visibleRatio, ImVec2(-1.0f, 0.0f), overlay);

    ImGui::Spacing();
    ImGui::Checkbox("Enable Frustum Culling", &cullingInfo.enableFrustum);
    ImGui::Checkbox("Enable Cone Backface Culling", &cullingInfo.enableCone);
    ImGui::Checkbox("Enable Hi-Z Occlusion", &cullingInfo.enableHiZ);
    if (!cullingInfo.enableHiZ) {
        ImGui::BeginDisabled();
        ImGui::Checkbox("Enable Two-Phase Rescue", &cullingInfo.enableTwoPhase);
        ImGui::EndDisabled();
    } else {
        ImGui::Checkbox("Enable Two-Phase Rescue", &cullingInfo.enableTwoPhase);
    }
    ImGui::Checkbox("Freeze Culling View (3rd Person Debug)", &cullingInfo.freezeCullingView);
}

void DrawRayTracingSection(RtDiagnosticsInfo& rtInfo) noexcept {
    ImGui::Separator();
    ImGui::TextColored(ImVec4(0.38f, 0.72f, 1.0f, 1.0f), "Hardware Ray Tracing");

    if (rtInfo.rtSupported) {
        ImGui::TextColored(
            ImVec4(0.25f, 0.90f, 0.45f, 1.0f),
            "RT Core: ACTIVE (Compaction %s)",
            rtInfo.blasCompacted ? "ON" : "PENDING"
        );
    } else {
        ImGui::TextColored(ImVec4(0.65f, 0.65f, 0.65f, 1.0f), "RT Core: UNAVAILABLE (Raster Fallback)");
    }

    if (rtInfo.blasUncompactedBytes > 0u) {
        const double uncompMiB = static_cast<double>(rtInfo.blasUncompactedBytes) / (1024.0 * 1024.0);
        if (rtInfo.blasCompacted && rtInfo.blasCompactedBytes > 0u) {
            const double compMiB = static_cast<double>(rtInfo.blasCompactedBytes) / (1024.0 * 1024.0);
            const double savedBytes = static_cast<double>(rtInfo.blasUncompactedBytes) -
                                      static_cast<double>(rtInfo.blasCompactedBytes);
            const double savedPct = std::max(0.0, 100.0 * savedBytes / static_cast<double>(rtInfo.blasUncompactedBytes));
            ImGui::Text("BLAS: %.2f MiB -> %.2f MiB (%.1f%% saved)", uncompMiB, compMiB, savedPct);
        } else {
            ImGui::Text("BLAS: %.2f MiB (uncompacted)", uncompMiB);
        }
    }

    ImGui::SliderFloat("Sun Intensity", &rtInfo.sunIntensity, 0.0f, 10.0f, "%.2f");
    ImGui::BeginDisabled(!rtInfo.rtSupported);
    ImGui::Checkbox("Enable RT Shadows", &rtInfo.enableRtShadows);
    ImGui::Checkbox("Enable ReSTIR DI (Emissive + HDRI)", &rtInfo.enableRestirDi);
    ImGui::Checkbox("Enable 1-Bounce RTGI", &rtInfo.enableRtgi);
    ImGui::Checkbox("Enable Spatial Hash Grid (SHaRC)", &rtInfo.enableHashGrid);
    ImGui::Checkbox("Enable Shadow Terminator Fix", &rtInfo.enableTerminatorFix);
    ImGui::SliderFloat("Sun Disk Angle (deg)", &rtInfo.sunDiskAngleDeg, 0.0f, 3.0f, "%.3f deg");
    ImGui::SliderFloat("Terminator Fix Strength", &rtInfo.terminatorFixStrength, 0.0f, 1.0f, "%.2f");
    ImGui::EndDisabled();

    ImGui::Separator();
    ImGui::Checkbox("Progressive Accumulation (Still Camera)", &rtInfo.enableProgressiveAccum);
    if (rtInfo.enableProgressiveAccum) {
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(0.38f, 0.90f, 0.55f, 1.0f), "(%u spp)", rtInfo.accumSampleCount);
    }
}

void DrawCameraSection(CameraDiagnosticsInfo& cameraInfo) noexcept {
    ImGui::Separator();
    ImGui::TextColored(ImVec4(0.38f, 0.72f, 1.0f, 1.0f), "Camera Controls");

    const char* modes[] = { "Orbit mode", "Fly mode" };
    ImGui::Combo("Mode", &cameraInfo.mode, modes, 2);

    ImGui::Text("Position: [%.2f, %.2f, %.2f]", cameraInfo.posX, cameraInfo.posY, cameraInfo.posZ);
    if (cameraInfo.mode == 0) {
        ImGui::Text("Target: [%.2f, %.2f, %.2f]", cameraInfo.targetX, cameraInfo.targetY, cameraInfo.targetZ);
    }

    ImGui::SliderFloat("Speed", &cameraInfo.moveSpeed, 0.5f, 20.0f, "%.1f");
    ImGui::SliderFloat("Sensitivity", &cameraInfo.mouseSensitivity, 0.01f, 1.0f, "%.2f");

    if (ImGui::Button("Reset Camera View")) {
        cameraInfo.requestReset = true;
    }
}

} // namespace

void ImGuiLayer::DrawDiagnostics(float frameTimeMs, float fps, double vramGB, std::string_view gpuName, CameraDiagnosticsInfo* cameraInfo, CullingDiagnosticsInfo* cullingInfo, RenderDiagnosticsInfo* renderInfo, RtDiagnosticsInfo* rtInfo) noexcept {
    VPX_PROFILE_ZONE_COLOR("ImGuiLayer::DrawDiagnostics", ::vpx::profile_color::k_Renderer);
    (void)frameTimeMs;
    (void)fps;

    ImGuiIO& io = ImGui::GetIO();
    const float smoothedFps = io.Framerate;
    const float smoothedMs = 1000.0f / (smoothedFps > 0.0f ? smoothedFps : 1.0f);

    ImGui::SetNextWindowPos(ImVec2(15.0f, 15.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.85f);

    if (ImGui::Begin("VanPrismX Diagnostics", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        DrawPerformanceSection(gpuName, vramGB, smoothedMs, smoothedFps);
        if (renderInfo)  DrawRenderControlsSection(*renderInfo);
        if (rtInfo)      DrawRayTracingSection(*rtInfo);
        if (cullingInfo) DrawCullingSection(*cullingInfo);
        if (cameraInfo)  DrawCameraSection(*cameraInfo);
    }
    ImGui::End();
}

void ImGuiLayer::Shutdown() noexcept {
    VPX_PROFILE_ZONE_COLOR("ImGuiLayer::Shutdown", ::vpx::profile_color::k_Renderer);
    if (m_context) {
        VkDevice device = m_context->GetDevice();
        if (device != VK_NULL_HANDLE && m_vulkanInitialized) {
            VPX_VK_CHECK(vkDeviceWaitIdle(device), "vkDeviceWaitIdle (ImGui Shutdown)");
        }

        if (m_vulkanInitialized) {
            ImGui_ImplVulkan_Shutdown();
            m_vulkanInitialized = false;
        }
        if (m_glfwInitialized) {
            ImGui_ImplGlfw_Shutdown();
            m_glfwInitialized = false;
        }
        if (m_contextCreated) {
            ImGui::DestroyContext();
            m_contextCreated = false;
        }

        if (m_descriptorPool != VK_NULL_HANDLE && device != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, m_descriptorPool, nullptr);
            m_descriptorPool = VK_NULL_HANDLE;
        }

        VPX_LOG_INFO(UI, "Dear ImGui Shutdown successfully");
    }
    m_context = nullptr;
}

} // End of namespace vpx::ui
