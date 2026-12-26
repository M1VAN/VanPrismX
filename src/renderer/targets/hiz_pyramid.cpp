#include "renderer/targets/hiz_pyramid.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/vk_check.h"

#include <algorithm>
#include <bit>
#include <format>

namespace vpx::renderer {

namespace {

[[nodiscard]] VkExtent2D ComputeFloorPotExtent(uint32_t screenWidth, uint32_t screenHeight) noexcept {
    return VkExtent2D{
        .width = std::max(1u, std::bit_floor(screenWidth)),
        .height = std::max(1u, std::bit_floor(screenHeight))
    };
}

[[nodiscard]] uint32_t ComputeMipCount(VkExtent2D extent) noexcept {
    return static_cast<uint32_t>(std::bit_width(std::max(extent.width, extent.height)));
}

void SetDebugName(
    [[maybe_unused]] VkDevice device,
    [[maybe_unused]] VkObjectType type,
    [[maybe_unused]] uint64_t handle,
    [[maybe_unused]] std::string_view name
) noexcept {
#ifndef NDEBUG
    if (vkSetDebugUtilsObjectNameEXT == nullptr || name.empty()) {
        return;
    }
    const std::string nameStr(name);
    const VkDebugUtilsObjectNameInfoEXT nameInfo{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
        .objectType = type,
        .objectHandle = handle,
        .pObjectName = nameStr.c_str()
    };
    vkSetDebugUtilsObjectNameEXT(device, &nameInfo);
#endif
}

} // namespace

std::string_view HiZPyramidErrorToString(HiZPyramidError error) noexcept {
    switch (error) {
        case HiZPyramidError::InvalidDimensions:          return "HiZPyramid dimensions must be greater than 0";
        case HiZPyramidError::ImageCreationFailed:        return "Failed to allocate HiZPyramid image via VMA";
        case HiZPyramidError::ImageViewCreationFailed:    return "Failed to create HiZPyramid image view";
        case HiZPyramidError::BindlessRegistrationFailed: return "Failed to register HiZPyramid in BindlessHeap";
    }
    return "Unknown HiZPyramid Error";
}

HiZPyramid::HiZPyramid(PrivateToken) noexcept {}

HiZPyramid::HiZPyramid(HiZPyramid&& other) noexcept
    : m_context(other.m_context)
    , m_bindlessHeap(other.m_bindlessHeap)
    , m_image(other.m_image)
    , m_allocation(other.m_allocation)
    , m_fullView(other.m_fullView)
    , m_mipViews(std::move(other.m_mipViews))
    , m_bindlessHandle(other.m_bindlessHandle)
    , m_extent(other.m_extent)
    , m_mipCount(other.m_mipCount)
    , m_debugName(std::move(other.m_debugName)) {
    other.m_context = nullptr;
    other.m_bindlessHeap = nullptr;
    other.m_image = VK_NULL_HANDLE;
    other.m_allocation = VK_NULL_HANDLE;
    other.m_fullView = VK_NULL_HANDLE;
    other.m_bindlessHandle = {};
    other.m_extent = { 0, 0 };
    other.m_mipCount = 0;
}

HiZPyramid& HiZPyramid::operator=(HiZPyramid&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = other.m_context;
        m_bindlessHeap = other.m_bindlessHeap;
        m_image = other.m_image;
        m_allocation = other.m_allocation;
        m_fullView = other.m_fullView;
        m_mipViews = std::move(other.m_mipViews);
        m_bindlessHandle = other.m_bindlessHandle;
        m_extent = other.m_extent;
        m_mipCount = other.m_mipCount;
        m_debugName = std::move(other.m_debugName);

        other.m_context = nullptr;
        other.m_bindlessHeap = nullptr;
        other.m_image = VK_NULL_HANDLE;
        other.m_allocation = VK_NULL_HANDLE;
        other.m_fullView = VK_NULL_HANDLE;
        other.m_bindlessHandle = {};
        other.m_extent = { 0, 0 };
        other.m_mipCount = 0;
    }
    return *this;
}

std::expected<std::unique_ptr<HiZPyramid>, HiZPyramidError>
HiZPyramid::Create(
    const rhi::Context& context,
    rhi::BindlessHeap& bindlessHeap,
    const HiZPyramidCreateInfo& info
) noexcept {
    VPX_PROFILE_ZONE_COLOR("HiZPyramid::Create", ::vpx::profile_color::Renderer);

    if (info.screenWidth == 0 || info.screenHeight == 0) {
        VPX_LOG_ERROR(Render, "HiZPyramid::Create failed: invalid dimensions ({}x{})",
                      info.screenWidth, info.screenHeight);
        return std::unexpected(HiZPyramidError::InvalidDimensions);
    }

    auto pyramid = std::make_unique<HiZPyramid>(PrivateToken{});
    pyramid->m_context = &context;
    pyramid->m_bindlessHeap = &bindlessHeap;
    pyramid->m_extent = ComputeFloorPotExtent(info.screenWidth, info.screenHeight);
    pyramid->m_mipCount = ComputeMipCount(pyramid->m_extent);
    pyramid->m_debugName = info.debugName;

    auto res = pyramid->CreateInternal();
    if (!res.has_value()) {
        return std::unexpected(res.error());
    }

    VPX_LOG_INFO(Render, "Created HiZPyramid ({}x{}, {} mips, screen {}x{}, bindless slot {}) [{}]",
                 pyramid->m_extent.width, pyramid->m_extent.height, pyramid->m_mipCount,
                 info.screenWidth, info.screenHeight, pyramid->m_bindlessHandle.GetIndex(),
                 pyramid->m_debugName);
    return pyramid;
}

std::expected<void, HiZPyramidError> HiZPyramid::CreateInternal() noexcept {
    VkDevice device = m_context->GetDevice();

    const VkImageCreateInfo imageInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = Format,
        .extent = { .width = m_extent.width, .height = m_extent.height, .depth = 1 },
        .mipLevels = m_mipCount,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_STORAGE_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
    };

    const VmaAllocationCreateInfo allocInfo{
        .flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
    };

    VkResult res = vmaCreateImage(
        m_context->GetAllocator(),
        &imageInfo,
        &allocInfo,
        &m_image,
        &m_allocation,
        nullptr
    );
    VPX_VK_CHECK(res, "vmaCreateImage (HiZPyramid)");
    if (res != VK_SUCCESS) {
        return std::unexpected(HiZPyramidError::ImageCreationFailed);
    }
    SetDebugName(device, VK_OBJECT_TYPE_IMAGE, std::bit_cast<uint64_t>(m_image), m_debugName);

    const VkImageViewCreateInfo fullViewInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = m_image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = Format,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = m_mipCount,
            .baseArrayLayer = 0,
            .layerCount = 1
        }
    };
    res = vkCreateImageView(device, &fullViewInfo, nullptr, &m_fullView);
    VPX_VK_CHECK(res, "vkCreateImageView (HiZPyramid full)");
    if (res != VK_SUCCESS) {
        DestroyResources();
        return std::unexpected(HiZPyramidError::ImageViewCreationFailed);
    }
#ifndef NDEBUG
    SetDebugName(device, VK_OBJECT_TYPE_IMAGE_VIEW, std::bit_cast<uint64_t>(m_fullView),
                 std::format("{}_FullView", m_debugName));
#endif

    m_mipViews.resize(m_mipCount, VK_NULL_HANDLE);
    for (uint32_t mip = 0; mip < m_mipCount; ++mip) {
        const VkImageViewCreateInfo mipViewInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = m_image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = Format,
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = mip,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1
            }
        };
        res = vkCreateImageView(device, &mipViewInfo, nullptr, &m_mipViews[mip]);
        VPX_VK_CHECK(res, "vkCreateImageView (HiZPyramid mip)");
        if (res != VK_SUCCESS) {
            DestroyResources();
            return std::unexpected(HiZPyramidError::ImageViewCreationFailed);
        }
#ifndef NDEBUG
        SetDebugName(device, VK_OBJECT_TYPE_IMAGE_VIEW, std::bit_cast<uint64_t>(m_mipViews[mip]),
                     std::format("{}_Mip{}", m_debugName, mip));
#endif
    }

    auto regRes = m_bindlessHeap->RegisterTexture(m_fullView);
    if (!regRes.has_value()) {
        VPX_LOG_ERROR(Render, "HiZPyramid failed to register in BindlessHeap: {}",
                      rhi::BindlessErrorToString(regRes.error()));
        DestroyResources();
        return std::unexpected(HiZPyramidError::BindlessRegistrationFailed);
    }
    m_bindlessHandle = regRes.value();

    return {};
}

std::expected<void, HiZPyramidError>
HiZPyramid::Resize(uint32_t screenWidth, uint32_t screenHeight) noexcept {
    VPX_PROFILE_ZONE_COLOR("HiZPyramid::Resize", ::vpx::profile_color::Renderer);

    if (!m_context || !m_bindlessHeap) {
        VPX_LOG_ERROR(Render, "HiZPyramid::Resize called on uninitialized or destroyed instance");
        return std::unexpected(HiZPyramidError::ImageCreationFailed);
    }

    if (screenWidth == 0 || screenHeight == 0) {
        return std::unexpected(HiZPyramidError::InvalidDimensions);
    }

    const VkExtent2D newExtent = ComputeFloorPotExtent(screenWidth, screenHeight);
    if (newExtent.width == m_extent.width && newExtent.height == m_extent.height) {
        return {};
    }

    DestroyResources();
    m_extent = newExtent;
    m_mipCount = ComputeMipCount(m_extent);

    auto res = CreateInternal();
    if (!res.has_value()) {
        m_extent = { 0, 0 };
        m_mipCount = 0;
        return res;
    }

    VPX_LOG_INFO(Render, "Resized HiZPyramid to {}x{} ({} mips, screen {}x{}, bindless slot {}) [{}]",
                 m_extent.width, m_extent.height, m_mipCount,
                 screenWidth, screenHeight, m_bindlessHandle.GetIndex(), m_debugName);
    return res;
}

VkImageView HiZPyramid::GetMipView(uint32_t mip) const noexcept {
    return (mip < m_mipViews.size()) ? m_mipViews[mip] : VK_NULL_HANDLE;
}

VkExtent2D HiZPyramid::GetMipExtent(uint32_t mip) const noexcept {
    if (mip >= m_mipCount) {
        return { 0, 0 };
    }
    return VkExtent2D{
        .width = std::max(1u, m_extent.width >> mip),
        .height = std::max(1u, m_extent.height >> mip)
    };
}

void HiZPyramid::DestroyResources() noexcept {
    if (!m_context) {
        return;
    }

    VkDevice device = m_context->GetDevice();
    VmaAllocator allocator = m_context->GetAllocator();

    // Reclaim the bindless slot immediately without disturbing pendingDeletes FIFO order.
    // Callers guarantee GPU idle on resize/destroy.
    if (m_bindlessHeap && m_bindlessHandle.IsValid()) {
        m_bindlessHeap->UnregisterImmediate(m_bindlessHandle);
        m_bindlessHandle = {};
    }

    for (VkImageView view : m_mipViews) {
        if (view != VK_NULL_HANDLE) {
            vkDestroyImageView(device, view, nullptr);
        }
    }
    m_mipViews.clear();

    if (m_fullView != VK_NULL_HANDLE) {
        vkDestroyImageView(device, m_fullView, nullptr);
        m_fullView = VK_NULL_HANDLE;
    }

    if (m_image != VK_NULL_HANDLE && m_allocation != VK_NULL_HANDLE) {
        vmaDestroyImage(allocator, m_image, m_allocation);
        m_image = VK_NULL_HANDLE;
        m_allocation = VK_NULL_HANDLE;
    }
}

void HiZPyramid::Destroy() noexcept {
    DestroyResources();
    m_context = nullptr;
    m_bindlessHeap = nullptr;
    m_extent = { 0, 0 };
    m_mipCount = 0;
}

} // namespace vpx::renderer
