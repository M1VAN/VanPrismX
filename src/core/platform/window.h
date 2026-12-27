#pragma once

#include "core/platform/input_state.h"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <expected>
#include <span>
#include <string_view>

namespace vpx::core {

enum class WindowError : uint8_t {
    PlatformInitFailed,
    PlatformNotInitialized,
    WindowCreationFailed
};

[[nodiscard]] std::string_view WindowErrorToString(WindowError error) noexcept;

// Move-only RAII guard for the underlying windowing backend lifecycle (eliminates global ref-counting).
class PlatformContext final {
public:
    PlatformContext() noexcept = default;
    ~PlatformContext() { Shutdown(); }

    PlatformContext(const PlatformContext&) = delete;
    PlatformContext& operator=(const PlatformContext&) = delete;

    PlatformContext(PlatformContext&& other) noexcept;
    PlatformContext& operator=(PlatformContext&& other) noexcept;

    [[nodiscard]] static std::expected<PlatformContext, WindowError> Create() noexcept;

    void Shutdown() noexcept;
    [[nodiscard]] bool IsValid() const noexcept { return m_initialized; }

private:
    explicit PlatformContext(bool initialized) noexcept : m_initialized(initialized) {}

    bool m_initialized = false;
};

struct WindowCreateInfo {
    uint32_t width = 1280;
    uint32_t height = 720;
    std::string_view title = "VanPrismX Engine";
    bool vsync = true;
    bool resizable = true;
};

class Window final {
public:
    Window() = default;
    ~Window() { Shutdown(); }

    // Move-only RAII semantics
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    Window(Window&& other) noexcept;
    Window& operator=(Window&& other) noexcept;

    [[nodiscard]] std::expected<void, WindowError> Init(
        const PlatformContext& platform,
        const WindowCreateInfo& info
    ) noexcept;
    void Shutdown() noexcept;

    void PollEvents() noexcept;
    [[nodiscard]] bool ShouldClose() const noexcept;
    [[nodiscard]] InputState PollInputState() const noexcept;

    // Vulkan & Opaque Native Accessors
    [[nodiscard]] VkResult CreateVulkanSurface(VkInstance instance, VkSurfaceKHR* outSurface) const noexcept;
    [[nodiscard]] std::span<const char* const> GetRequiredVulkanInstanceExtensions() const noexcept;
    [[nodiscard]] void* GetNativeHandle() const noexcept { return m_window; }

    // Getters
    [[nodiscard]] uint32_t GetWidth() const noexcept { return m_width; }
    [[nodiscard]] uint32_t GetHeight() const noexcept { return m_height; }
    [[nodiscard]] uint32_t GetFramebufferWidth() const noexcept { return m_framebufferWidth; }
    [[nodiscard]] uint32_t GetFramebufferHeight() const noexcept { return m_framebufferHeight; }
    [[nodiscard]] bool IsMinimized() const noexcept { return m_minimized; }

private:
    void* m_window = nullptr;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_framebufferWidth = 0;
    uint32_t m_framebufferHeight = 0;
    bool m_minimized = false;

    friend struct WindowCallbackBridge;
};

} // End of namespace vpx::core
