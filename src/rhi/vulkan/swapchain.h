#pragma once

#include "rhi/vulkan/context.h"
#include "core/platform/window.h"

#include <volk.h>

#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include <vk_mem_alloc.h>

#include <cstdint>
#include <expected>
#include <span>
#include <memory>
#include <string_view>
#include <vector>

namespace vpx::rhi {

enum class SwapchainError : uint8_t {
    InvalidContextOrWindow,
    SurfaceCapabilitiesFailed,
    NoSuitableFormatFound,
    SwapchainCreationFailed,
    ImageViewCreationFailed,
    DepthImageCreationFailed
};

[[nodiscard]] std::string_view SwapchainErrorToString(SwapchainError error) noexcept;

struct SwapchainCreateInfo {
    const Context* context = nullptr;
    const core::Window* window = nullptr;
    bool vsync = true;
};

struct SwapchainImage { // Give each swapchain image its own dedicated renderFinishedSemaphore (to not conflict with other frames in flight)
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSemaphore renderFinishedSemaphore = VK_NULL_HANDLE; // Per-swapchain image presentation semaphore
};

struct DepthBuffer {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_D32_SFLOAT;
};

class Swapchain final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    // Public constructor requiring PrivateToken (Enforces Factory Pattern via Create)
    explicit Swapchain(PrivateToken) noexcept;
    ~Swapchain() { Destroy(); }

    // Move-only RAII semantics
    Swapchain(const Swapchain&) = delete;
    Swapchain& operator=(const Swapchain&) = delete;

    Swapchain(Swapchain&& other) noexcept;
    Swapchain& operator=(Swapchain&& other) noexcept;

    // Factory Method: Returns either a fully valid OR a SwapchainError
    [[nodiscard]] static std::expected<std::unique_ptr<Swapchain>, SwapchainError>
    Create(const SwapchainCreateInfo& info) noexcept;

    void Destroy() noexcept;

    // Swapchain Operations
    [[nodiscard]] std::expected<void, SwapchainError> Recreate(uint32_t width, uint32_t height) noexcept;
    [[nodiscard]] VkResult AcquireNextImage(VkSemaphore presentCompleteSemaphore, uint32_t* outImageIndex) noexcept;
    // QueuePresent now automatically uses m_images[imageIndex].renderFinishedSemaphore
    [[nodiscard]] VkResult QueuePresent(VkQueue presentQueue, uint32_t imageIndex) noexcept;

    // Getter for SubmitFrame
    [[nodiscard]] VkSemaphore GetRenderFinishedSemaphore(uint32_t imageIndex) const noexcept { return m_images[imageIndex].renderFinishedSemaphore; }

    // Getters
    [[nodiscard]] VkSwapchainKHR GetHandle() const noexcept { return m_swapchain; }
    [[nodiscard]] VkFormat GetImageFormat() const noexcept { return m_colorFormat; }
    [[nodiscard]] VkColorSpaceKHR GetColorSpace() const noexcept { return m_colorSpace; }
    [[nodiscard]] VkExtent2D GetExtent() const noexcept { return m_extent; }
    [[nodiscard]] std::span<const SwapchainImage> GetImages() const noexcept { return m_images; }
    [[nodiscard]] uint32_t GetImageCount() const noexcept { return static_cast<uint32_t>(m_images.size()); }
    [[nodiscard]] VkImage GetDepthImage() const noexcept { return m_depthBuffer.image; }
    [[nodiscard]] VkImageView GetDepthImageView() const noexcept { return m_depthBuffer.view; }
    [[nodiscard]] VkFormat GetDepthFormat() const noexcept { return m_depthBuffer.format; }

private:
    std::expected<void, SwapchainError> InitInternal(const SwapchainCreateInfo& info) noexcept;
    bool ChooseSurfaceFormat(VkPhysicalDevice device, VkSurfaceKHR surface) noexcept;
    bool ChoosePresentMode(VkPhysicalDevice device, VkSurfaceKHR surface, bool vsync) noexcept;
    bool ChooseExtent(const VkSurfaceCapabilitiesKHR& capabilities, uint32_t width, uint32_t height) noexcept;
    bool CreateImageViews() noexcept;
    bool CreateDepthBuffer() noexcept;
    void CleanupViewsAndDepth() noexcept;

    const Context* m_context = nullptr;
    VkSwapchainKHR m_swapchain = VK_NULL_HANDLE;

    VkFormat m_colorFormat = VK_FORMAT_B8G8R8A8_SRGB;
    VkColorSpaceKHR m_colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    VkPresentModeKHR m_presentMode = VK_PRESENT_MODE_FIFO_KHR;
    VkExtent2D m_extent{0, 0};

    std::vector<SwapchainImage> m_images;
    DepthBuffer m_depthBuffer;

    bool m_vsync = true;
};
} // End of namespace rhi
