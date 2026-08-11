#include "rhi/vulkan/context.h"
#include "rhi/vulkan/swapchain.h"
#include "core/platform/window.h"
#include "core/logging.h"

#include <chrono>
#include <cstdlib>
#include <thread>

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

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

    // 3. Initialize Vulkan 1.3 Context
    ::vpx::rhi::ContextCreateInfo contextInfo{
        .window = &window,
        .appName = "VanPrismX Engine",
        .enableValidationLayers = true
    };

    auto contextResult = ::vpx::rhi::Context::Create(contextInfo);
    if (!contextResult.has_value()) {
        VPX_LOG_FATAL(App, "Failed to initialize Vulkan 1.3 Context: {}", ::vpx::rhi::ContextErrorToString(contextResult.error()));
        window.Shutdown();
        ::vpx::core::ShutdownLogging();
        return EXIT_FAILURE;
    }

    // Move unique_ptr to context handle
    std::unique_ptr<::vpx::rhi::Context> context = std::move(contextResult.value());

    // Print GPU Diagnostics
    const auto& gpuInfo = context->GetGpuInfo();
    double vramGB = static_cast<double>(gpuInfo.vramBytes) / (1024.0 * 1024.0 * 1024.0);
    VPX_LOG_INFO(App, "Vulkan Context active on GPU: {} ({:.2f} GB VRAM)", gpuInfo.name, vramGB);

    // 4. Initialize Vulkan Swapchain
    ::vpx::rhi::SwapchainCreateInfo swapchainInfo{
        .context = context.get(),
        .window = &window,
        .vsync = true
    };

    auto swapchainResult = ::vpx::rhi::Swapchain::Create(swapchainInfo);
    if (!swapchainResult.has_value()) {
        VPX_LOG_FATAL(App, "Failed to initialize Vulkan Swapchain: {}", ::vpx::rhi::SwapchainErrorToString(swapchainResult.error()));
        context.reset();
        window.Shutdown();
        ::vpx::core::ShutdownLogging();
        return EXIT_FAILURE;
    }

    std::unique_ptr<::vpx::rhi::Swapchain> swapchain = std::move(swapchainResult.value());

    VPX_LOG_INFO(App, "Entering main application loop...");

    // 4. Main Loop
    while (!window.ShouldClose()) {
        window.PollEvents();

        // Minimization Guard: Sleep 16ms to prevent 100% CPU spinning while minimized
        if (window.IsMinimized()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
            continue;
        }

        // Per frame log flush
        ::vpx::core::FlushLogging();
    }

    // 5. Clean Shutdown
    VPX_LOG_INFO(App, "Exiting main application loop...");

    // Explicit Window and logging Shutdown
    swapchain.reset();
    context.reset();
    window.Shutdown();
    ::vpx::core::ShutdownLogging();

    return EXIT_SUCCESS;
}
