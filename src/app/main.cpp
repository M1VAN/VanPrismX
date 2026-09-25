#include "renderer/renderer.h"
#include "core/platform/window.h"
#include "core/logging.h"
#include "core/platform/path.h"

#include <chrono>
#include <cstdlib>
#include <thread>

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    // Establish Canonical Project Root & Working Directory
    const auto projectRoot = ::vpx::core::platform::FindProjectRoot();
    std::error_code ec;
    std::filesystem::current_path(projectRoot, ec);

    // 1. Initialize Logging Sybsystem First
    ::vpx::core::InitLogging("vanprismx.log");

    VPX_LOG_INFO(App, "==========================================");
    VPX_LOG_INFO(App, " Starting VanPrismX Engine v0.1.0 ");
    VPX_LOG_INFO(App, "==========================================");

    // Verification Logs for Debug vs Release Macro Testing
    VPX_LOG_TRACE(App, "This is a TRACE log (Compiled out in Release mode)");
    VPX_LOG_DEBUG(App, "This is a DEBUG log (Compiled out in Release mode)");
    VPX_LOG_INFO(App,  "This is an INFO log (Active in Debug and Release)");
    VPX_LOG_WARN(App,  "This is a WARN log (Triggers synchronous auto-flush)");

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

    // 3. Initialize Renderer (Context, Swapchain & FrameManager)
    ::vpx::renderer::RendererCreateInfo rendererInfo{
        .window = &window,
        .appName = "VanPrismX Engine",
        .vsync = true,
        .enableValidationLayers = true
    };

    auto rendererResult = ::vpx::renderer::Renderer::Create(rendererInfo);
    if (!rendererResult.has_value()) {
        VPX_LOG_FATAL(App, "Failed to initialize Renderer: {}", ::vpx::renderer::RendererErrorToString(rendererResult.error()));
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
            VPX_LOG_ERROR(App, "DrawFrame failed: {}", ::vpx::renderer::RendererErrorToString(drawResult.error()));
        }

        // Per frame log flush
        ::vpx::core::FlushLogging();
    }

    // 5. Clean Shutdown
    VPX_LOG_INFO(App, "Exiting main application loop...");

    // Explicit Window and logging Shutdown
    renderer->Shutdown();
    window.Shutdown();
    ::vpx::core::ShutdownLogging();

    return EXIT_SUCCESS;
}
