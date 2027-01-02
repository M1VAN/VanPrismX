#include "app/cli_options.h"
#include "core/logging.h"
#include "core/platform/input_state.h"
#include "core/platform/path.h"
#include "core/platform/window.h"
#include "core/threading/job_system.h"
#include "renderer/renderer.h"
#include "ui/imgui_layer.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <system_error>
#include <thread>

#ifdef VPX_ASAN_ACTIVE
// WHY: NVIDIA's Linux Vulkan driver maps VA ranges that collide with ASan's
// protected shadow gap; protect_shadow_gap=0 prevents spurious startup crashes.
extern "C" const char* __asan_default_options() {
    return "protect_shadow_gap=0:detect_stack_use_after_return=1:strict_string_checks=1:halt_on_error=1";
}
#endif

namespace {

struct LoopResult {
    uint32_t renderedFrames = 0;
    uint32_t failedFrames = 0;
};

void RecordImGuiOverlay(VkCommandBuffer cmd, void* userData) noexcept {
    if (auto* imgui = static_cast<::vpx::ui::ImGuiLayer*>(userData)) {
        imgui->Render(cmd);
    }
}

void BuildDiagnosticsFrame(::vpx::renderer::Renderer& renderer, ::vpx::ui::ImGuiLayer& imgui) noexcept {
    const auto stats = renderer.GetStats();
    auto settings = renderer.GetSettings();

    ::vpx::ui::CameraDiagnosticsInfo camInfo{
        .mode = (settings.cameraMode == ::vpx::renderer::CameraMode::Orbit) ? 0 : 1,
        .posX = stats.cameraPosition.x,
        .posY = stats.cameraPosition.y,
        .posZ = stats.cameraPosition.z,
        .targetX = stats.cameraTarget.x,
        .targetY = stats.cameraTarget.y,
        .targetZ = stats.cameraTarget.z,
        .moveSpeed = settings.cameraMoveSpeed,
        .mouseSensitivity = settings.cameraSensitivity,
        .requestReset = false
    };

    ::vpx::ui::CullingDiagnosticsInfo cullingInfo{
        .totalMeshlets = stats.totalMeshlets,
        .visibleMeshlets = stats.visibleMeshlets,
        .frustumCulled = stats.frustumCulled,
        .coneCulled = stats.coneCulled,
        .phase1Occluded = stats.phase1Occluded,
        .phase1Visible = stats.phase1Visible,
        .phase2Rescued = stats.phase2Rescued,
        .hizWidth = stats.hizWidth,
        .hizHeight = stats.hizHeight,
        .hizMipCount = stats.hizMipCount,
        .historyValid = stats.historyValid,
        .enableFrustum = settings.enableFrustum,
        .enableCone = settings.enableCone,
        .enableHiZ = settings.enableHiZ,
        .enableTwoPhase = settings.enableTwoPhase,
        .freezeCullingView = settings.freezeCullingView
    };

    ::vpx::ui::RenderDiagnosticsInfo renderInfo{
        .debugMode = settings.debugMode,
        .toneMapMode = settings.toneMapMode,
        .exposureEV = settings.exposureEV,
        .hizMipPreview = settings.hizMipPreview,
        .hizMipCount = stats.hizMipCount
    };

    ::vpx::ui::RtDiagnosticsInfo rtInfo{
        .blasUncompactedBytes = stats.blasUncompactedBytes,
        .blasCompactedBytes = stats.blasCompactedBytes,
        .accumSampleCount = stats.accumSampleCount,
        .sunIntensity = settings.sunIntensity,
        .sunDiskAngleDeg = settings.sunDiskAngleDeg,
        .terminatorFixStrength = settings.terminatorFixStrength,
        .rtSupported = stats.rtSupported,
        .blasCompacted = stats.blasCompacted,
        .enableRtShadows = settings.enableRtShadows,
        .enableTerminatorFix = settings.enableTerminatorFix,
        .enableRestirDi = settings.enableRestirDi,
        .enableRtgi = settings.enableRtgi,
        .enableHashGrid = settings.enableHashGrid,
        .enableProgressiveAccum = settings.enableProgressiveAccum
    };

    imgui.DrawDiagnostics(stats.frameTimeMs, stats.fps, stats.vramGB, stats.gpuName, &camInfo, &cullingInfo, &renderInfo, &rtInfo);
    imgui.EndFrame();

    settings.debugMode = renderInfo.debugMode;
    settings.toneMapMode = renderInfo.toneMapMode;
    settings.exposureEV = renderInfo.exposureEV;
    settings.hizMipPreview = renderInfo.hizMipPreview;
    settings.sunIntensity = rtInfo.sunIntensity;
    settings.sunDiskAngleDeg = rtInfo.sunDiskAngleDeg;
    settings.terminatorFixStrength = rtInfo.terminatorFixStrength;
    settings.enableRtShadows = rtInfo.enableRtShadows;
    settings.enableTerminatorFix = rtInfo.enableTerminatorFix;
    settings.enableRestirDi = rtInfo.enableRestirDi;
    settings.enableRtgi = rtInfo.enableRtgi;
    settings.enableHashGrid = rtInfo.enableHashGrid;
    settings.enableProgressiveAccum = rtInfo.enableProgressiveAccum;
    settings.enableFrustum = cullingInfo.enableFrustum;
    settings.enableCone = cullingInfo.enableCone;
    settings.enableHiZ = cullingInfo.enableHiZ;
    settings.enableTwoPhase = cullingInfo.enableTwoPhase;
    settings.freezeCullingView = cullingInfo.freezeCullingView;
    settings.cameraMode = (camInfo.mode == 0) ? ::vpx::renderer::CameraMode::Orbit : ::vpx::renderer::CameraMode::Fly;
    settings.cameraMoveSpeed = camInfo.moveSpeed;
    settings.cameraSensitivity = camInfo.mouseSensitivity;
    settings.requestCameraReset = camInfo.requestReset;

    renderer.ApplySettings(settings);
}

LoopResult RunMainLoop(
    ::vpx::core::Window& window,
    ::vpx::renderer::Renderer& renderer,
    ::vpx::ui::ImGuiLayer& imgui,
    uint32_t smokeFrames
) noexcept {
    LoopResult result{};
    const ::vpx::renderer::UiRecordCallback uiCallback{
        .record = &RecordImGuiOverlay,
        .userData = &imgui
    };

    while (!window.ShouldClose()) {
        window.PollEvents();

        if (window.IsMinimized()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
            continue;
        }

        // Begin ImGui frame before polling input so io.MouseWheel & WantCapture* reflect this frame.
        imgui.BeginFrame();
        ::vpx::core::InputState input = window.PollInputState();
        input.scrollDeltaY = imgui.GetMouseWheelDelta();
        input.uiWantsMouse = imgui.WantCaptureMouse();
        input.uiWantsKeyboard = imgui.WantCaptureKeyboard();

        BuildDiagnosticsFrame(renderer, imgui);

        auto drawResult = renderer.DrawFrame(input, uiCallback);
        if (!drawResult.has_value()) {
            ++result.failedFrames;
            VPX_LOG_ERROR(App, "DrawFrame failed: {}", ::vpx::renderer::RendererErrorToString(drawResult.error()));
            if (smokeFrames > 0) {
                break;
            }
        } else if (drawResult.value()) {
            ++result.renderedFrames;
        }

        ::vpx::core::FlushLogging();

        if (smokeFrames > 0 && result.renderedFrames >= smokeFrames) {
            break;
        }
    }

    return result;
}

} // namespace

int main(int argc, char** argv) {
    const auto projectRoot = ::vpx::core::platform::FindProjectRoot();
    std::error_code ec;
    std::filesystem::current_path(projectRoot, ec);

    ::vpx::core::InitLogging("vanprismx.log");
    VPX_LOG_INFO(App, "==========================================");
    VPX_LOG_INFO(App, " Starting VanPrismX Engine v0.1.0 ");
    VPX_LOG_INFO(App, "==========================================");

    // Verification Logs for Debug vs Release Macro Testing
    VPX_LOG_TRACE(App, "This is a TRACE log (Compiled out in Release mode)");
    VPX_LOG_DEBUG(App, "This is a DEBUG log (Compiled out in Release mode)");
    VPX_LOG_INFO(App,  "This is an INFO log (Active in Debug and Release)");
    VPX_LOG_WARN(App,  "This is a WARN log (Triggers synchronous auto-flush)");

    auto cliOpts = ::vpx::app::ParseCliArgs(argc, argv);
    if (!cliOpts.has_value()) {
        ::vpx::core::ShutdownLogging();
        return EXIT_FAILURE;
    }

    auto platformRes = ::vpx::core::PlatformContext::Create();
    if (!platformRes.has_value()) {
        VPX_LOG_FATAL(App, "Failed to initialize platform: {}", ::vpx::core::WindowErrorToString(platformRes.error()));
        ::vpx::core::ShutdownLogging();
        return EXIT_FAILURE;
    }
    auto platform = std::move(platformRes.value());

    ::vpx::core::Window window;
    if (auto winRes = window.Init(platform, {}); !winRes.has_value()) {
        VPX_LOG_FATAL(App, "Failed to initialize window: {}", ::vpx::core::WindowErrorToString(winRes.error()));
        ::vpx::core::ShutdownLogging();
        return EXIT_FAILURE;
    }

    auto jobSystemResult = ::vpx::core::JobSystem::Create();
    if (!jobSystemResult.has_value()) {
        VPX_LOG_FATAL(App, "Failed to initialize JobSystem");
        window.Shutdown();
        ::vpx::core::ShutdownLogging();
        return EXIT_FAILURE;
    }
    auto jobSystem = std::move(jobSystemResult.value());

    std::atomic<uint32_t> validationErrors{0};
    auto rendererResult = ::vpx::renderer::Renderer::Create({
        .window = &window,
        .jobSystem = jobSystem.get(),
        .appName = "VanPrismX Engine",
        .initialHdriPath = cliOpts->hdriPath,
        .vsync = true,
        .enableValidationLayers = true,
        .forceValidationInRelease = cliOpts->requireValidation || cliOpts->syncVal || cliOpts->gpuAv || cliOpts->shaderPrintf,
        .requireValidationLayers = cliOpts->requireValidation,
        .enableSyncValidation = cliOpts->syncVal,
        .enableGpuAssistedValidation = cliOpts->gpuAv,
        .enableShaderPrintf = cliOpts->shaderPrintf,
        .enableRayTracing = !cliOpts->disableRt,
        .validationErrorCounter = &validationErrors
    });
    if (!rendererResult.has_value()) {
        VPX_LOG_FATAL(App, "Failed to initialize Renderer: {}", ::vpx::renderer::RendererErrorToString(rendererResult.error()));
        jobSystem.reset();
        window.Shutdown();
        ::vpx::core::ShutdownLogging();
        return EXIT_FAILURE;
    }
    auto renderer = std::move(rendererResult.value());

    auto imguiResult = ::vpx::ui::ImGuiLayer::Create({
        .window = &window,
        .context = renderer->GetContext(),
        .swapchain = renderer->GetSwapchain(),
        .enableDarkTheme = true,
        .enableDocking = true,
        .enableViewports = false
    });
    if (!imguiResult.has_value()) {
        VPX_LOG_FATAL(App, "Failed to initialize ImGuiLayer: {}", ::vpx::ui::UiErrorToString(imguiResult.error()));
        renderer->Shutdown();
        renderer.reset();
        jobSystem.reset();
        window.Shutdown();
        ::vpx::core::ShutdownLogging();
        return EXIT_FAILURE;
    }
    auto imgui = std::move(imguiResult.value());

    const auto& gpuInfo = renderer->GetContext()->GetGpuInfo();
    const double vramGB = static_cast<double>(gpuInfo.vramBytes) / (1024.0 * 1024.0 * 1024.0);
    VPX_LOG_INFO(App, "Vulkan Context active on GPU: {} ({:.2f} GB VRAM)", gpuInfo.name, vramGB);
    VPX_LOG_INFO(App, "Entering main application loop...");

    const LoopResult loop = RunMainLoop(window, *renderer, *imgui, cliOpts->smokeFrames);

    VPX_LOG_INFO(App, "Exiting main application loop...");
    // Destroy ImGui BEFORE Renderer::Shutdown() so VkDevice is still alive for vkDestroyDescriptorPool
    imgui.reset();
    renderer->Shutdown();
    renderer.reset();
    jobSystem.reset();
    window.Shutdown();
    platform.Shutdown();

    const uint32_t totalValidationErrors = validationErrors.load(std::memory_order_relaxed);
    if (cliOpts->smokeFrames > 0) {
        VPX_LOG_INFO(App, "Smoke test finished: renderedFrames={}, failedFrames={}, validationErrors={}",
                     loop.renderedFrames, loop.failedFrames, totalValidationErrors);
    }

    ::vpx::core::ShutdownLogging();

    if (cliOpts->smokeFrames > 0 &&
        (loop.failedFrames > 0 || loop.renderedFrames < cliOpts->smokeFrames || totalValidationErrors > 0)) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
