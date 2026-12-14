#include "app/cli_options.h"
#include "renderer/renderer.h"
#include "core/platform/window.h"
#include "core/logging.h"
#include "core/platform/path.h"
#include "core/threading/job_system.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <thread>

#ifdef VPX_ASAN_ACTIVE
// WHY: NVIDIA's Linux Vulkan driver maps VA ranges that collide with ASan's
// protected shadow gap; protect_shadow_gap=0 prevents spurious startup crashes.
extern "C"
#ifdef _MSC_VER
__declspec(dllexport)
#endif
const char* __asan_default_options() {
    return "protect_shadow_gap=0:detect_stack_use_after_return=1:strict_string_checks=1:halt_on_error=1";
}
#endif

int main(int argc, char** argv) {
    // Establish Canonical Project Root & Working Directory
    const auto projectRoot = ::vpx::core::platform::FindProjectRoot();
    std::error_code ec;
    std::filesystem::current_path(projectRoot, ec);

    // 1. Initialize Logging Subsystem First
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

    // 2. Initialize Window
    ::vpx::core::WindowCreateInfo windowInfo{
        .width = 1280,
        .height = 720,
        .title = "VanPrismX Engine",
        .vsync = true,
        .resizable = true
    };

    ::vpx::core::Window window;
    if (!window.Init(windowInfo)) {
        VPX_LOG_FATAL(App, "Failed to initialize application window");
        ::vpx::core::ShutdownLogging();
        return EXIT_FAILURE;
    }

    // 2b. Initialize JobSystem (enkiTS work-stealing workers + pinned external I/O thread)
    auto jobSystemResult = ::vpx::core::JobSystem::Create();
    if (!jobSystemResult.has_value()) {
        VPX_LOG_FATAL(App, "Failed to initialize JobSystem");
        window.Shutdown();
        ::vpx::core::ShutdownLogging();
        return EXIT_FAILURE;
    }
    auto jobSystem = std::move(jobSystemResult.value());

    // 3. Initialize Renderer (Context, Swapchain & FrameManager)
    std::atomic<uint32_t> validationErrors{0};
    ::vpx::renderer::RendererCreateInfo rendererInfo{
        .window = &window,
        .jobSystem = jobSystem.get(),
        .appName = "VanPrismX Engine",
        .vsync = true,
        .enableValidationLayers = true,
        .forceValidationInRelease = cliOpts->requireValidation || cliOpts->syncVal || cliOpts->gpuAv || cliOpts->shaderPrintf,
        .requireValidationLayers = cliOpts->requireValidation,
        .enableSyncValidation = cliOpts->syncVal,
        .enableGpuAssistedValidation = cliOpts->gpuAv,
        .enableShaderPrintf = cliOpts->shaderPrintf,
        .validationErrorCounter = &validationErrors
    };

    auto rendererResult = ::vpx::renderer::Renderer::Create(rendererInfo);
    if (!rendererResult.has_value()) {
        VPX_LOG_FATAL(App, "Failed to initialize Renderer: {}", ::vpx::renderer::RendererErrorToString(rendererResult.error()));
        jobSystem.reset();
        window.Shutdown();
        ::vpx::core::ShutdownLogging();
        return EXIT_FAILURE;
    }

    auto renderer = std::move(rendererResult.value());

    // Print GPU Diagnostics
    const auto& gpuInfo = renderer->GetContext()->GetGpuInfo();
    double vramGB = static_cast<double>(gpuInfo.vramBytes) / (1024.0 * 1024.0 * 1024.0);
    VPX_LOG_INFO(App, "Vulkan Context active on GPU: {} ({:.2f} GB VRAM)", gpuInfo.name, vramGB);

    VPX_LOG_INFO(App, "Entering main application loop...");

    // 4. Main Rendering Loop
    uint32_t renderedFrames = 0;
    uint32_t failedFrames = 0;
    while (!window.ShouldClose()) {
        window.PollEvents();

        // Minimization Guard: Sleep 16ms to prevent 100% CPU spinning while minimized
        if (window.IsMinimized()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
            continue;
        }

        // Draw Frame
        auto drawResult = renderer->DrawFrame();
        if (!drawResult.has_value()) {
            ++failedFrames;
            VPX_LOG_ERROR(App, "DrawFrame failed: {}", ::vpx::renderer::RendererErrorToString(drawResult.error()));
            if (cliOpts->smokeFrames > 0) {
                break;
            }
        } else if (drawResult.value()) {
            ++renderedFrames;
        }

        // Per frame log flush
        ::vpx::core::FlushLogging();

        if (cliOpts->smokeFrames > 0 && renderedFrames >= cliOpts->smokeFrames) {
            break;
        }
    }

    // 5. Clean Shutdown (Full teardown before reading validationErrors so vkDestroy* errors are counted)
    VPX_LOG_INFO(App, "Exiting main application loop...");

    renderer->Shutdown();
    renderer.reset();
    jobSystem.reset();
    window.Shutdown();

    const uint32_t totalValidationErrors = validationErrors.load(std::memory_order_relaxed);
    if (cliOpts->smokeFrames > 0) {
        VPX_LOG_INFO(App, "Smoke test finished: renderedFrames={}, failedFrames={}, validationErrors={}",
                     renderedFrames, failedFrames, totalValidationErrors);
    }

    ::vpx::core::ShutdownLogging();

    if (cliOpts->smokeFrames > 0 &&
        (failedFrames > 0 || renderedFrames < cliOpts->smokeFrames || totalValidationErrors > 0)) {
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
