#include "core/platform/window.h"

#include "core/assert.h"
#include "core/logging.h"

#include <GLFW/glfw3.h>

#include <string>
#include <utility>

namespace vpx::core {

struct WindowCallbackBridge {
    static void OnError(int errorCode, const char* description) noexcept {
        VPX_LOG_ERROR(Core, "GLFW Error [{}]: {}", errorCode, description ? description : "Unknown");
    }

    static void OnWindowSize(GLFWwindow* handle, int width, int height) noexcept {
        auto* window = static_cast<Window*>(glfwGetWindowUserPointer(handle));
        if (!window) return;
        window->m_width = static_cast<uint32_t>(width);
        window->m_height = static_cast<uint32_t>(height);
    }

    static void OnFramebufferSize(GLFWwindow* handle, int width, int height) noexcept {
        auto* window = static_cast<Window*>(glfwGetWindowUserPointer(handle));
        if (!window) return;
        window->m_framebufferWidth = static_cast<uint32_t>(width);
        window->m_framebufferHeight = static_cast<uint32_t>(height);
        window->m_minimized = (width == 0 || height == 0);
        VPX_LOG_DEBUG(Core, "Window framebuffer resized to {}x{} (Minimized: {})",
                      window->m_framebufferWidth, window->m_framebufferHeight,
                      window->m_minimized ? "true" : "false");
    }

    static void OnWindowIconify(GLFWwindow* handle, int iconified) noexcept {
        auto* window = static_cast<Window*>(glfwGetWindowUserPointer(handle));
        if (!window) return;
        window->m_minimized = (iconified != 0);
        VPX_LOG_DEBUG(Core, "Window iconified state changed: {}", window->m_minimized ? "minimized" : "restored");
    }
};

namespace {

[[nodiscard]] GLFWwindow* ToGlfw(void* handle) noexcept {
    return static_cast<GLFWwindow*>(handle);
}

} // namespace

std::string_view WindowErrorToString(WindowError error) noexcept {
    switch (error) {
        case WindowError::PlatformInitFailed:     return "Failed to initialize platform windowing backend (GLFW)";
        case WindowError::PlatformNotInitialized: return "PlatformContext is not initialized";
        case WindowError::WindowCreationFailed:   return "Failed to create native window";
    }
    return "Unknown Window Error";
}

PlatformContext::PlatformContext(PlatformContext&& other) noexcept
    : m_initialized(std::exchange(other.m_initialized, false)) {}

PlatformContext& PlatformContext::operator=(PlatformContext&& other) noexcept {
    if (this != &other) {
        Shutdown();
        m_initialized = std::exchange(other.m_initialized, false);
    }
    return *this;
}

std::expected<PlatformContext, WindowError> PlatformContext::Create() noexcept {
    glfwSetErrorCallback(WindowCallbackBridge::OnError);
    if (!glfwInit()) {
        VPX_LOG_FATAL(Core, "Failed to initialize GLFW!");
        return std::unexpected(WindowError::PlatformInitFailed);
    }
    return PlatformContext(true);
}

void PlatformContext::Shutdown() noexcept {
    if (m_initialized) {
        glfwTerminate();
        m_initialized = false;
    }
}

Window::Window(Window&& other) noexcept
    : m_window(std::exchange(other.m_window, nullptr))
    , m_width(std::exchange(other.m_width, 0u))
    , m_height(std::exchange(other.m_height, 0u))
    , m_framebufferWidth(std::exchange(other.m_framebufferWidth, 0u))
    , m_framebufferHeight(std::exchange(other.m_framebufferHeight, 0u))
    , m_minimized(std::exchange(other.m_minimized, false)) {
    if (m_window != nullptr) {
        glfwSetWindowUserPointer(ToGlfw(m_window), this);
    }
}

Window& Window::operator=(Window&& other) noexcept {
    if (this != &other) {
        Shutdown();
        m_window = std::exchange(other.m_window, nullptr);
        m_width = std::exchange(other.m_width, 0u);
        m_height = std::exchange(other.m_height, 0u);
        m_framebufferWidth = std::exchange(other.m_framebufferWidth, 0u);
        m_framebufferHeight = std::exchange(other.m_framebufferHeight, 0u);
        m_minimized = std::exchange(other.m_minimized, false);
        if (m_window != nullptr) {
            glfwSetWindowUserPointer(ToGlfw(m_window), this);
        }
    }
    return *this;
}

std::expected<void, WindowError> Window::Init(
    const PlatformContext& platform,
    const WindowCreateInfo& info
) noexcept {
    if (!platform.IsValid()) {
        VPX_LOG_ERROR(Core, "Window::Init failed: PlatformContext is not initialized");
        return std::unexpected(WindowError::PlatformNotInitialized);
    }

    Shutdown();
    m_width = info.width;
    m_height = info.height;

    // Configure GLFW for Vulkan (no OpenGL context)
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, info.resizable ? GLFW_TRUE : GLFW_FALSE);

    const std::string titleStr(info.title);
    GLFWwindow* handle = glfwCreateWindow(
        static_cast<int>(info.width),
        static_cast<int>(info.height),
        titleStr.c_str(),
        nullptr,
        nullptr
    );

    if (!handle) {
        VPX_LOG_ERROR(Core, "Failed to create GLFW window: '{}' ({}x{})", info.title, info.width, info.height);
        return std::unexpected(WindowError::WindowCreationFailed);
    }
    m_window = handle;

    glfwSetWindowUserPointer(handle, this);
    glfwSetWindowSizeCallback(handle, WindowCallbackBridge::OnWindowSize);
    glfwSetFramebufferSizeCallback(handle, WindowCallbackBridge::OnFramebufferSize);
    glfwSetWindowIconifyCallback(handle, WindowCallbackBridge::OnWindowIconify);

    // Force window manager to map and bring window to front on Linux/Wayland
    glfwShowWindow(handle);
    glfwFocusWindow(handle);

    int fbWidth = 0;
    int fbHeight = 0;
    glfwGetFramebufferSize(handle, &fbWidth, &fbHeight);
    m_framebufferWidth = static_cast<uint32_t>(fbWidth);
    m_framebufferHeight = static_cast<uint32_t>(fbHeight);
    m_minimized = (fbWidth == 0 || fbHeight == 0);

    VPX_LOG_INFO(Core, "Created window '{}' [{}x{}] (Framebuffer: {}x{})",
                 info.title, m_width, m_height, m_framebufferWidth, m_framebufferHeight);
    return {};
}

void Window::Shutdown() noexcept {
    if (m_window != nullptr) {
        glfwDestroyWindow(ToGlfw(m_window));
        m_window = nullptr;
        m_width = 0;
        m_height = 0;
        m_framebufferWidth = 0;
        m_framebufferHeight = 0;
        m_minimized = false;
        VPX_LOG_INFO(Core, "Window destroyed successfully");
    }
}

void Window::PollEvents() noexcept {
    glfwPollEvents();
}

bool Window::ShouldClose() const noexcept {
    if (m_window == nullptr) return true;
    return glfwWindowShouldClose(ToGlfw(m_window)) != 0;
}

InputState Window::PollInputState() const noexcept {
    InputState state{};
    GLFWwindow* handle = ToGlfw(m_window);
    if (handle == nullptr) {
        return state;
    }

    glfwGetCursorPos(handle, &state.cursorX, &state.cursorY);
    state.mouseLeft   = (glfwGetMouseButton(handle, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS);
    state.mouseRight  = (glfwGetMouseButton(handle, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS);
    state.mouseMiddle = (glfwGetMouseButton(handle, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS);

    state.keyW     = (glfwGetKey(handle, GLFW_KEY_W) == GLFW_PRESS);
    state.keyA     = (glfwGetKey(handle, GLFW_KEY_A) == GLFW_PRESS);
    state.keyS     = (glfwGetKey(handle, GLFW_KEY_S) == GLFW_PRESS);
    state.keyD     = (glfwGetKey(handle, GLFW_KEY_D) == GLFW_PRESS);
    state.keyQ     = (glfwGetKey(handle, GLFW_KEY_Q) == GLFW_PRESS);
    state.keyE     = (glfwGetKey(handle, GLFW_KEY_E) == GLFW_PRESS);
    state.keySpace = (glfwGetKey(handle, GLFW_KEY_SPACE) == GLFW_PRESS);
    state.keyShift = (glfwGetKey(handle, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS);
    state.keyCtrl  = (glfwGetKey(handle, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS);
    return state;
}

VkResult Window::CreateVulkanSurface(VkInstance instance, VkSurfaceKHR* outSurface) const noexcept {
    VPX_ASSERT(m_window != nullptr, "Cannot create Vulkan surface on an uninitialized window");
    VPX_ASSERT(outSurface != nullptr, "Output surface pointer must not be null");
    return glfwCreateWindowSurface(instance, ToGlfw(m_window), nullptr, outSurface);
}

std::span<const char* const> Window::GetRequiredVulkanInstanceExtensions() const noexcept {
    uint32_t extCount = 0;
    const char** exts = glfwGetRequiredInstanceExtensions(&extCount);
    if (exts == nullptr || extCount == 0) {
        return {};
    }
    return { exts, extCount };
}

} // End of namespace vpx::core
