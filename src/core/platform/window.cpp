#include "window.h"
#include "../logging.h"
#include "../assert.h"

#include <atomic>
#include <vulkan/vulkan.h>
#include <GLFW/glfw3.h>

namespace vpx::core {

namespace {
    static std::atomic<uint32_t> s_glfwWindowCount{0};
} // End of anonymous namespace

Window::Window(Window&& other) noexcept
    : m_window(other.m_window)
    , m_width(other.m_width)
    , m_height(other.m_height)
    , m_framebufferWidth(other.m_framebufferWidth)
    , m_framebufferHeight(other.m_framebufferHeight)
    , m_minimized(other.m_minimized) {
        other.m_window = nullptr;
        other.m_width = 0;
        other.m_height = 0;
        other.m_framebufferWidth = 0;
        other.m_framebufferHeight = 0;
        other.m_minimized = false;
}

Window& Window::operator=(Window&& other) noexcept {
    if (this != &other) {
        Shutdown();

        m_window = other.m_window;
        m_width = other.m_width;
        m_height = other.m_height;
        m_framebufferWidth = other.m_framebufferWidth;
        m_framebufferHeight = other.m_framebufferHeight;
        m_minimized = other.m_minimized;

        other.m_window = nullptr;
        other.m_width = 0;
        other.m_height = 0;
        other.m_framebufferWidth = 0;
        other.m_framebufferHeight = 0;
        other.m_minimized = false;
    }
    return *this;
}

bool Window::Init(const WindowCreateInfo& info) {
    // 1. Global GLFW Ref-Counting
    if (s_glfwWindowCount == 0) {
        glfwSetErrorCallback(GlfwErrorCallback);
        if (!glfwInit()) {
            VPX_LOG_FATAL(Core, "Failed to initialize GLFW!");
            return false;
        }
    }

    m_width = info.width;
    m_height = info.height;

    // Configure GLFW for Vulkan (no OpenGL context)
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, info.resizable ? GLFW_TRUE : GLFW_FALSE);

    // Fix: Safely construct null-terminated std::string for C API glfwCreateWindow
    std::string titleStr(info.title);

    m_window = glfwCreateWindow(
        static_cast<int>(info.width),
        static_cast<int>(info.height),
        titleStr.c_str(),
        nullptr,
        nullptr
    );

    if (!m_window) {
        VPX_LOG_ERROR(Core, "Failed to create GLFW window: '{}' ({}x{})", info.title, info.width, info.height);
        if (s_glfwWindowCount == 0) {
            glfwTerminate();
        }
        return false;
    }

    s_glfwWindowCount++;

    // User Pointer for GLFW Static Callbacks
    glfwSetWindowUserPointer(m_window, this);
    glfwSetWindowSizeCallback(m_window, GlfwWindowSizeCallback);
    glfwSetFramebufferSizeCallback(m_window, GlfwFramebufferSizeCallback);
    glfwSetWindowIconifyCallback(m_window, GlfwWindowIconifyCallback);

    // Force window manager to map and bring window to front on Linux/Wayland
    glfwShowWindow(m_window);
    glfwFocusWindow(m_window);

    // Query Initial Framebuffer Size Immediately
    int fbWidth = 0;
    int fbHeight = 0;
    glfwGetFramebufferSize(m_window, &fbWidth, &fbHeight);
    m_framebufferWidth = static_cast<uint32_t>(fbWidth);
    m_framebufferHeight = static_cast<uint32_t>(fbHeight);
    m_minimized = (fbWidth == 0 || fbHeight == 0);

    VPX_LOG_INFO(Core, "Created window '{}' [{}x{}] (Framebuffer: {}x{})", info.title, m_width, m_height, m_framebufferWidth, m_framebufferHeight);

    return true;
}

void Window::Shutdown() {
    if (m_window) {
        glfwDestroyWindow(m_window);
        m_window = nullptr;

        m_width = 0;
        m_height = 0;
        m_framebufferWidth = 0;
        m_framebufferHeight = 0;
        m_minimized = false;

        s_glfwWindowCount--;
        if (s_glfwWindowCount == 0) {
            glfwTerminate(); // Only terminate GLFW when LAST window is closed
        }

        VPX_LOG_INFO(Core, "Window destroyed successfully");
    }
}

void Window::PollEvents() {
    glfwPollEvents();
}

bool Window::ShouldClose() const {
    if (!m_window) return true;
    return glfwWindowShouldClose(m_window) != 0;
}

// Pure C Vulkan Surface Creation Helper
VkResult Window::CreateVulkanSurface(VkInstance instance, VkSurfaceKHR* outSurface) const {
    VPX_ASSERT(m_window != nullptr, "Cannot create Vulkan surface on an uninitialized window");
    VPX_ASSERT(outSurface != nullptr, "Output surface pointer must not be null");
    return glfwCreateWindowSurface(instance, m_window, nullptr, outSurface);
}

// Static Callbacks
void Window::GlfwErrorCallback(int errorCode, const char* description) noexcept {
    VPX_LOG_ERROR(Core, "GLFW Error [{}]: {}", errorCode, description ? description : "Unknown");
}

void Window::GlfwWindowSizeCallback(GLFWwindow* handle, int width, int height) noexcept {
    auto* window = static_cast<Window*>(glfwGetWindowUserPointer(handle));
    if (!window) return;

    window->m_width = static_cast<uint32_t>(width);
    window->m_height = static_cast<uint32_t>(height);
}

void Window::GlfwFramebufferSizeCallback(GLFWwindow* handle, int width, int height) noexcept {
    auto* window = static_cast<Window*>(glfwGetWindowUserPointer(handle));
    if (!window) return;

    window->m_framebufferWidth = static_cast<uint32_t>(width);
    window->m_framebufferHeight = static_cast<uint32_t>(height);
    window->m_minimized = (width == 0 || height == 0);

    VPX_LOG_DEBUG(Core, "Window framebuffer resized to {}x{} (Minimized: {})", window->m_framebufferWidth, window->m_framebufferHeight, window->m_minimized ? "true" : "false");
}

void Window::GlfwWindowIconifyCallback(GLFWwindow* handle, int iconified) noexcept {
    auto* window = static_cast<Window*>(glfwGetWindowUserPointer(handle));
    if (!window) return;

    window->m_minimized = (iconified != 0);
    VPX_LOG_DEBUG(Core, "Window iconified state changed: {}", window->m_minimized ? "minimized" : "restored");
}

} // End of namespace vpx::core
