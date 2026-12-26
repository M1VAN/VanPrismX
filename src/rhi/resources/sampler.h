#pragma once

#include "rhi/vulkan/context.h"

#include <volk.h>

#include <cstdint>
#include <expected>
#include <memory>
#include <string_view>

namespace vpx::rhi {

enum class SamplerError : uint8_t {
    InvalidContext,
    CreationFailed
};

[[nodiscard]] std::string_view SamplerErrorToString(SamplerError error) noexcept;

struct SamplerCreateInfo {
    const Context* context = nullptr;
    VkFilter magFilter = VK_FILTER_LINEAR;
    VkFilter minFilter = VK_FILTER_LINEAR;
    VkSamplerMipmapMode mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    VkSamplerAddressMode addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VkSamplerAddressMode addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VkSamplerAddressMode addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    float maxAnisotropy = 16.0f;
    float minLod = 0.0f;
    float maxLod = VK_LOD_CLAMP_NONE;
    VkSamplerReductionMode reductionMode = VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
    std::string_view debugName = "VulkanSampler";
};

class Sampler final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit Sampler(PrivateToken) noexcept;
    ~Sampler() { Destroy(); }

    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;
    Sampler(Sampler&& other) noexcept;
    Sampler& operator=(Sampler&& other) noexcept;

    [[nodiscard]] static std::expected<std::unique_ptr<Sampler>, SamplerError>
    Create(const SamplerCreateInfo& info) noexcept;

    void Destroy() noexcept;

    [[nodiscard]] VkSampler GetHandle() const noexcept { return m_sampler; }

private:
    [[nodiscard]] std::expected<void, SamplerError> InitInternal(const SamplerCreateInfo& info) noexcept;

    const Context* m_context = nullptr;
    VkSampler m_sampler = VK_NULL_HANDLE;
};

} // namespace vpx::rhi
