#include "rhi/resources/sampler.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/vk_check.h"

#include <algorithm>
#include <string>

namespace vpx::rhi {

std::string_view SamplerErrorToString(SamplerError error) noexcept {
    switch (error) {
        case SamplerError::InvalidContext: return "Invalid Context provided to Sampler";
        case SamplerError::CreationFailed: return "vkCreateSampler failed";
    }
    return "Unknown Sampler Error";
}

Sampler::Sampler(PrivateToken) noexcept {}

Sampler::Sampler(Sampler&& other) noexcept
    : m_context(other.m_context)
    , m_sampler(other.m_sampler) {
    other.m_context = nullptr;
    other.m_sampler = VK_NULL_HANDLE;
}

Sampler& Sampler::operator=(Sampler&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = other.m_context;
        m_sampler = other.m_sampler;
        other.m_context = nullptr;
        other.m_sampler = VK_NULL_HANDLE;
    }
    return *this;
}

std::expected<std::unique_ptr<Sampler>, SamplerError>
Sampler::Create(const SamplerCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("Sampler::Create", ::vpx::profile_color::Pipeline);

    if (!info.context || info.context->GetDevice() == VK_NULL_HANDLE) {
        return std::unexpected(SamplerError::InvalidContext);
    }

    auto sampler = std::make_unique<Sampler>(PrivateToken{});
    auto initRes = sampler->InitInternal(info);
    if (!initRes.has_value()) {
        return std::unexpected(initRes.error());
    }
    return sampler;
}

std::expected<void, SamplerError> Sampler::InitInternal(const SamplerCreateInfo& info) noexcept {
    m_context = info.context;
    const float hwMaxAniso = std::max(1.0f, m_context->GetGpuInfo().maxSamplerAnisotropy);
    const bool enableAniso = (info.maxAnisotropy > 1.0f && hwMaxAniso > 1.0f);

    VkSamplerCreateInfo samplerInfo{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = info.magFilter,
        .minFilter = info.minFilter,
        .mipmapMode = info.mipmapMode,
        .addressModeU = info.addressModeU,
        .addressModeV = info.addressModeV,
        .addressModeW = info.addressModeW,
        .mipLodBias = 0.0f,
        .anisotropyEnable = enableAniso ? VK_TRUE : VK_FALSE,
        .maxAnisotropy = enableAniso ? std::min(info.maxAnisotropy, hwMaxAniso) : 1.0f,
        .compareEnable = VK_FALSE,
        .compareOp = VK_COMPARE_OP_ALWAYS,
        .minLod = info.minLod,
        .maxLod = info.maxLod,
        .borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
        .unnormalizedCoordinates = VK_FALSE
    };

    VkResult res = vkCreateSampler(m_context->GetDevice(), &samplerInfo, nullptr, &m_sampler);
    VPX_VK_CHECK(res, "vkCreateSampler");
    if (res != VK_SUCCESS) {
        VPX_LOG_ERROR(RHI, "vkCreateSampler failed for '{}'", info.debugName);
        return std::unexpected(SamplerError::CreationFailed);
    }

#ifndef NDEBUG
    if (vkSetDebugUtilsObjectNameEXT != nullptr && !info.debugName.empty()) {
        std::string nameStr(info.debugName);
        VkDebugUtilsObjectNameInfoEXT nameInfo{
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
            .objectType = VK_OBJECT_TYPE_SAMPLER,
            .objectHandle = reinterpret_cast<uint64_t>(m_sampler),
            .pObjectName = nameStr.c_str()
        };
        vkSetDebugUtilsObjectNameEXT(m_context->GetDevice(), &nameInfo);
    }
#endif

    return {};
}

void Sampler::Destroy() noexcept {
    if (!m_context || m_context->GetDevice() == VK_NULL_HANDLE) {
        return;
    }
    if (m_sampler != VK_NULL_HANDLE) {
        vkDestroySampler(m_context->GetDevice(), m_sampler, nullptr);
        m_sampler = VK_NULL_HANDLE;
    }
    m_context = nullptr;
}

} // namespace vpx::rhi
