#include "rhi/vulkan/swapchain.h"

#include "core/profiler.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/vk_check.h"

#include <algorithm>
#include <format>

#include <mutex>

namespace vpx::rhi {

std::string_view SwapchainErrorToString(SwapchainError error) noexcept {
    switch (error) {
        case SwapchainError::InvalidContextOrWindow: return "Invalid Context or Window Provided";
        case SwapchainError::SurfaceCapabilitiesFailed: return "Surface Capabilities Query Failed";
        case SwapchainError::NoSuitableFormatFound: return "No Suitable Swapchain Format Found";
        case SwapchainError::SwapchainCreationFailed: return "VkSwapchainKHR Creation Failed";
        case SwapchainError::ImageViewCreationFailed: return "VkImageView Creation Failed";
        case SwapchainError::DepthImageCreationFailed: return "Depth Buffer Allocation Failed";
    }
    return "Unknown Swapchain Error";
}

Swapchain::Swapchain(PrivateToken) noexcept {}

Swapchain::Swapchain(Swapchain&& other) noexcept
    : m_context(other.m_context)
    , m_swapchain(other.m_swapchain)
    , m_colorFormat(other.m_colorFormat)
    , m_colorSpace(other.m_colorSpace)
    , m_presentMode(other.m_presentMode)
    , m_extent(other.m_extent)
    , m_images(std::move(other.m_images))
    , m_depthBuffer(other.m_depthBuffer)
    , m_vsync(other.m_vsync) {

    other.m_context = nullptr;
    other.m_swapchain = VK_NULL_HANDLE;
    other.m_images.clear();
    other.m_depthBuffer = {};
}

Swapchain& Swapchain::operator=(Swapchain&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = other.m_context;
        m_swapchain = other.m_swapchain;
        m_colorFormat = other.m_colorFormat;
        m_colorSpace = other.m_colorSpace;
        m_presentMode = other.m_presentMode;
        m_extent = other.m_extent;
        m_images = std::move(other.m_images);
        m_depthBuffer = other.m_depthBuffer;
        m_vsync = other.m_vsync;

        other.m_context = nullptr;
        other.m_swapchain = VK_NULL_HANDLE;
        other.m_images.clear();
        other.m_depthBuffer = {};
    }
    return *this;
}

std::expected<std::unique_ptr<Swapchain>, SwapchainError>
Swapchain::Create(const SwapchainCreateInfo& info) noexcept {
    if (!info.context || !info.window) {
        VPX_LOG_ERROR(RHI, "Swapchain::Create failed: Null context or window provided");
        return std::unexpected(SwapchainError::InvalidContextOrWindow);
    }

    auto swapchain = std::make_unique<Swapchain>(PrivateToken{});
    auto result = swapchain->InitInternal(info);
    if (!result.has_value()) {
        return std::unexpected(result.error());
    }

    return swapchain;
}

std::expected<void, SwapchainError> Swapchain::InitInternal(const SwapchainCreateInfo& info) noexcept {
    m_context = info.context;
    m_vsync = info.vsync;

    VkPhysicalDevice physicalDevice = m_context->GetPhysicalDevice();
    VkSurfaceKHR surface = m_context->GetSurface();

    if (!ChooseSurfaceFormat(physicalDevice, surface)) return std::unexpected(SwapchainError::NoSuitableFormatFound);
    ChoosePresentMode(physicalDevice, surface, m_vsync);

    uint32_t fbWidth = info.window->GetFramebufferWidth();
    uint32_t fbHeight = info.window->GetFramebufferHeight();

    auto recreateResult = Recreate(fbWidth, fbHeight);
    if (!recreateResult.has_value()) {
        return std::unexpected(recreateResult.error());
    }

    VPX_LOG_INFO(RHI, "Created Vulkan Swapchain [{}x{}] (Format: {}, PresentMode: {})", m_extent.width, m_extent.height, static_cast<int>(m_colorFormat), static_cast<int>(m_presentMode));
    return {};
}

bool Swapchain::ChooseSurfaceFormat(VkPhysicalDevice device, VkSurfaceKHR surface) noexcept {
    uint32_t formatCount = 0;
    VkResult countRes = vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &formatCount, nullptr);
    VPX_VK_CHECK(countRes, "vkGetPhysicalDeviceSurfaceFormatsKHR (count)");

    if (countRes != VK_SUCCESS || formatCount == 0) return false;

    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    VkResult listRes = vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &formatCount, formats.data());
    VPX_VK_CHECK(listRes, "vkGetPhysicalDeviceSurfaceFormatsKHR (list)");
    if (listRes != VK_SUCCESS) return false;

    for (const auto& availableFormat : formats) {
        if ((availableFormat.format == VK_FORMAT_B8G8R8A8_SRGB || availableFormat.format == VK_FORMAT_R8G8B8A8_SRGB) &&
            availableFormat.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            m_colorFormat = availableFormat.format;
            m_colorSpace = availableFormat.colorSpace;
            return true;
        }
    }

    // Fallback to first format if preferred sRGB formats not found
    m_colorFormat = formats[0].format;
    m_colorSpace = formats[0].colorSpace;
    return true;
}

bool Swapchain::ChoosePresentMode(VkPhysicalDevice device, VkSurfaceKHR surface, bool vsync) noexcept {
    uint32_t modeCount = 0;
    VkResult countRes = vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &modeCount, nullptr);
    VPX_VK_CHECK(countRes, "vkGetPhysicalDeviceSurfacePresentModesKHR (count)");

    std::vector<VkPresentModeKHR> presentModes;
    if (countRes == VK_SUCCESS && modeCount > 0) {
        presentModes.resize(modeCount);
        VkResult listRes = vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &modeCount, presentModes.data());
        VPX_VK_CHECK(listRes, "vkGetPhysicalDeviceSurfacePresentModesKHR (list)");
        if (listRes != VK_SUCCESS) {
            presentModes.clear();
        }
    }

    if (vsync) {
        m_presentMode = VK_PRESENT_MODE_FIFO_KHR; // Guaranteed by Vulkan spec
        return true;
    }

    for (const auto& mode : presentModes) {
        if (mode == VK_PRESENT_MODE_MAILBOX_KHR) {
            m_presentMode = mode;
            return true;
        }
    }

    for (const auto& mode : presentModes) {
        if (mode == VK_PRESENT_MODE_IMMEDIATE_KHR) {
            m_presentMode = mode;
            return true;
        }
    }

    m_presentMode = VK_PRESENT_MODE_FIFO_KHR;
    return true;
}

bool Swapchain::ChooseExtent(const VkSurfaceCapabilitiesKHR& capabilities, uint32_t width, uint32_t height) noexcept {
    if (capabilities.currentExtent.width != UINT32_MAX) {
        m_extent = capabilities.currentExtent;
    } else {
        m_extent.width = std::clamp(width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width);
        m_extent.height = std::clamp(height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height);
    }
    return true;
}

std::expected<void, SwapchainError> Swapchain::Recreate(uint32_t width, uint32_t height) noexcept {
    VkDevice device = m_context->GetDevice();

    if (width == 0 || height == 0) {
        return {};
    }

    VPX_VK_CHECK(vkDeviceWaitIdle(device), "vkDeviceWaitIdle (Swapchain::Recreate)");

    VkSurfaceCapabilitiesKHR capabilities;
    VkResult capRes = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(m_context->GetPhysicalDevice(), m_context->GetSurface(), &capabilities);
    VPX_VK_CHECK(capRes, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    if (capRes != VK_SUCCESS) return std::unexpected(SwapchainError::SurfaceCapabilitiesFailed);

    ChooseExtent(capabilities, width, height);

    uint32_t imageCount = capabilities.minImageCount + 1;
    if (capabilities.maxImageCount > 0 && imageCount > capabilities.maxImageCount) {
        imageCount = capabilities.maxImageCount;
    }

    VkSwapchainKHR oldSwapchain = m_swapchain;
    CleanupViewsAndDepth();

    const auto& queueFamilies = m_context->GetQueueFamilies();
    uint32_t queueFamilyIndices[] = { queueFamilies.graphics.value(), queueFamilies.present.value() };

    VkSharingMode sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    uint32_t queueFamilyCount = 0;
    if (queueFamilies.graphics.value() != queueFamilies.present.value()) {
        sharingMode = VK_SHARING_MODE_CONCURRENT;
        queueFamilyCount = 2;
    }

    VkSwapchainCreateInfoKHR createInfo{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = m_context->GetSurface(),
        .minImageCount = imageCount,
        .imageFormat = m_colorFormat,
        .imageColorSpace = m_colorSpace,
        .imageExtent = m_extent,
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .imageSharingMode = sharingMode,
        .queueFamilyIndexCount = queueFamilyCount,
        .pQueueFamilyIndices = (sharingMode == VK_SHARING_MODE_CONCURRENT) ? queueFamilyIndices : nullptr,
        .preTransform = capabilities.currentTransform,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = m_presentMode,
        .clipped = VK_TRUE,
        .oldSwapchain = oldSwapchain
    };

    VkResult res = vkCreateSwapchainKHR(device, &createInfo, nullptr, &m_swapchain);

    if (oldSwapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(device, oldSwapchain, nullptr);
    }

    VPX_VK_CHECK(res, "vkCreateSwapchainKHR");
    if (res != VK_SUCCESS) {
        return std::unexpected(SwapchainError::SwapchainCreationFailed);
    }
    SetDebugObjectName(device, VK_OBJECT_TYPE_SWAPCHAIN_KHR, m_swapchain, "VanPrismX_Swapchain");

    if (!CreateImageViews()) return std::unexpected(SwapchainError::ImageViewCreationFailed);
    if (!CreateDepthBuffer()) return std::unexpected(SwapchainError::DepthImageCreationFailed);

    VPX_LOG_DEBUG(RHI, "Swapchain recreated [{}x{}]", m_extent.width, m_extent.height);
    return {};
}

bool Swapchain::CreateImageViews() noexcept {
    VkDevice device = m_context->GetDevice();

    uint32_t imageCount = 0;
    VkResult countRes = vkGetSwapchainImagesKHR(device, m_swapchain, &imageCount, nullptr);
    VPX_VK_CHECK(countRes, "vkGetSwapchainImagesKHR (count)");
    if (countRes != VK_SUCCESS || imageCount == 0) return false;

    std::vector<VkImage> rawImages(imageCount);
    VkResult listRes = vkGetSwapchainImagesKHR(device, m_swapchain, &imageCount, rawImages.data());
    VPX_VK_CHECK(listRes, "vkGetSwapchainImagesKHR (list)");
    if (listRes != VK_SUCCESS) return false;

    m_images.resize(imageCount);

    // Declare semaphore create info struct
    VkSemaphoreCreateInfo semaphoreInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO
    };

    for (size_t i = 0; i < imageCount; ++i) {
        m_images[i].image = rawImages[i];

        // Create View
        VkImageViewCreateInfo createInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = rawImages[i],
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = m_colorFormat,
            .components = {
                .r = VK_COMPONENT_SWIZZLE_IDENTITY,
                .g = VK_COMPONENT_SWIZZLE_IDENTITY,
                .b = VK_COMPONENT_SWIZZLE_IDENTITY,
                .a = VK_COMPONENT_SWIZZLE_IDENTITY
            },
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1
            }
        };

        VkResult res = vkCreateImageView(device, &createInfo, nullptr, &m_images[i].view);
        VPX_VK_CHECK(res, "vkCreateImageView");
        if (res != VK_SUCCESS) {
            return false;
        }

        // Create Per-Image Presentation Semaphore
        res = vkCreateSemaphore(device, &semaphoreInfo, nullptr, &m_images[i].renderFinishedSemaphore);
        VPX_VK_CHECK(res, "vkCreateSemaphore (RenderFinished)");
        if (res != VK_SUCCESS) return false;

    #ifndef NDEBUG
        SetDebugObjectName(device, VK_OBJECT_TYPE_IMAGE_VIEW, m_images[i].view, std::format("Swapchain_View_{}", i));
        SetDebugObjectName(device, VK_OBJECT_TYPE_SEMAPHORE, m_images[i].renderFinishedSemaphore, std::format("Swapchain_RenderFinishedSem_{}", i));
    #endif
    }

    return true;
}

bool Swapchain::CreateDepthBuffer() noexcept {
    VkDevice device = m_context->GetDevice();

    m_depthBuffer.format = VK_FORMAT_D32_SFLOAT;

    VkImageCreateInfo imageInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = m_depthBuffer.format,
        .extent = { .width = m_extent.width, .height = m_extent.height, .depth = 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };

    VmaAllocationCreateInfo allocInfo{
        .flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
    };

    VkResult res = vmaCreateImage(
        m_context->GetAllocator(),
        &imageInfo,
        &allocInfo,
        &m_depthBuffer.image,
        &m_depthBuffer.allocation,
        nullptr
    );

    VPX_VK_CHECK(res, "vmaCreateImage");
    if (res != VK_SUCCESS) {
        return false;
    }

    VkImageViewCreateInfo viewInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = m_depthBuffer.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = m_depthBuffer.format,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1
        }
    };

    res = vkCreateImageView(device, &viewInfo, nullptr, &m_depthBuffer.view);
    VPX_VK_CHECK(res, "vkCreateImageView (Swapchain Depth)");
    if (res != VK_SUCCESS) {
        return false;
    }
    SetDebugObjectName(device, VK_OBJECT_TYPE_IMAGE, m_depthBuffer.image, "Swapchain_DepthImage");
    SetDebugObjectName(device, VK_OBJECT_TYPE_IMAGE_VIEW, m_depthBuffer.view, "Swapchain_DepthImageView");
    return true;
}

void Swapchain::CleanupViewsAndDepth() noexcept {
    if (!m_context) return;
    VkDevice device = m_context->GetDevice();

    for (auto& img : m_images) {
        if (img.view != VK_NULL_HANDLE) {
            vkDestroyImageView(device, img.view, nullptr);
            img.view = VK_NULL_HANDLE;
        }
        if (img.renderFinishedSemaphore != VK_NULL_HANDLE) {
            vkDestroySemaphore(device, img.renderFinishedSemaphore, nullptr);
            img.renderFinishedSemaphore = VK_NULL_HANDLE;
        }
    }
    m_images.clear();

    if (m_depthBuffer.view != VK_NULL_HANDLE) {
        vkDestroyImageView(device, m_depthBuffer.view, nullptr);
        m_depthBuffer.view = VK_NULL_HANDLE;
    }

    if (m_depthBuffer.image != VK_NULL_HANDLE) {
        vmaDestroyImage(m_context->GetAllocator(), m_depthBuffer.image, m_depthBuffer.allocation);
        m_depthBuffer.image = VK_NULL_HANDLE;
        m_depthBuffer.allocation = VK_NULL_HANDLE;
    }
}

VkResult Swapchain::AcquireNextImage(VkSemaphore presentCompleteSemaphore, uint32_t* outImageIndex) noexcept {
    VPX_PROFILE_ZONE_COLOR("Swapchain::AcquireNextImage", ::vpx::profile_color::Present); // Profile acquisition

    return vkAcquireNextImageKHR(
        m_context->GetDevice(),
        m_swapchain,
        UINT64_MAX,
        presentCompleteSemaphore,
        VK_NULL_HANDLE,
        outImageIndex
    );
}

VkResult Swapchain::QueuePresent(VkQueue presentQueue, uint32_t imageIndex) noexcept {
    VPX_PROFILE_ZONE_COLOR("Swapchain::QueuePresent", ::vpx::profile_color::Present); // Profile present latency

    VkSemaphore renderCompleteSemaphore = m_images[imageIndex].renderFinishedSemaphore;

    VkPresentInfoKHR presentInfo{
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &renderCompleteSemaphore,
        .swapchainCount = 1,
        .pSwapchains = &m_swapchain,
        .pImageIndices = &imageIndex
    };

    if (std::mutex* sharedMutex = m_context->GetSharedQueueSubmitMutex()) {
        std::lock_guard<std::mutex> lock(*sharedMutex);
        return vkQueuePresentKHR(presentQueue, &presentInfo);
    }
    return vkQueuePresentKHR(presentQueue, &presentInfo);
}


void Swapchain::Destroy() noexcept {
    if (!m_context) return;

    VkDevice device = m_context->GetDevice();

    if (device != VK_NULL_HANDLE) {
        VPX_VK_CHECK(vkDeviceWaitIdle(device), "vkDeviceWaitIdle (Swapchain::Destroy)");
    }

    CleanupViewsAndDepth();

    if (m_swapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(device, m_swapchain, nullptr);
        m_swapchain = VK_NULL_HANDLE;
    }

    m_context = nullptr;
}

} // End of namespace vpx::rhi
