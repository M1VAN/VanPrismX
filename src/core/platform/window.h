#pragma once

#include <cstdint>
#include <string_view>
#include <vulkan/vulkan.h>

// Forward-declare GLFWwindow to keep GLFW headers out of engine headers
struct GLFWwindow;

namespace vpx::core {

struct WindowCreateInfo {
    uint32_t width = 1280;
    uint32_t height = 720;
    std::string_view title = "VanPrismX Engine";
    bool vsync = true;
    bool resizable = true;
};

class Window {
public:
    Window() = default;
    ~Window() { Shutdown(); }

    // Move-only RAII semantics
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    Window(Window&& other) noexcept;
    Window& operator=(Window&& other) noexcept;

    [[nodiscard]] bool Init(const WindowCreateInfo& info);
    void Shutdown();

    void PollEvents();
    [[nodiscard]] bool ShouldClose() const;

    // Vulkan & GLFW Native Accessors
    [[nodiscard]] VkResult CreateVulkanSurface(VkInstance instance, VkSurfaceKHR* outSurface) const;
    [[nodiscard]] GLFWwindow* GetGlfwWindow() const { return m_window; }

    // Getters
    [[nodiscard]] uint32_t GetWidth() const { return m_width; }
    [[nodiscard]] uint32_t GetHeight() const { return m_height; }
    [[nodiscard]] uint32_t GetFramebufferWidth() const { return m_framebufferWidth; }
    [[nodiscard]] uint32_t GetFramebufferHeight() const { return m_framebufferHeight; }
    [[nodiscard]] bool IsMinimized() const { return m_minimized; }
private:
    static void GlfwErrorCallback(int errorCode, const char* description) noexcept;
    static void GlfwWindowSizeCallback(GLFWwindow* handle, int width, int height) noexcept;
    static void GlfwFramebufferSizeCallback(GLFWwindow* handle, int width, int height) noexcept;
    static void GlfwWindowIconifyCallback(GLFWwindow* handle, int iconified) noexcept;

    GLFWwindow* m_window = nullptr;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_framebufferWidth = 0;
    uint32_t m_framebufferHeight = 0;
    bool m_minimized = false;
};

} // End of namespace vpx::core
