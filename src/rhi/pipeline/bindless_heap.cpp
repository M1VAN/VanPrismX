#include "rhi/pipeline/bindless_heap.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/resources/buffer.h"
#include "rhi/vulkan/barriers.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/immediate_submit.h"
#include "rhi/vulkan/vk_check.h"

#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

namespace vpx::rhi {

std::string_view BindlessErrorToString(BindlessError error) noexcept {
    switch (error) {
        case BindlessError::InvalidContext:       return "Invalid Context provided to BindlessHeap";
        case BindlessError::PoolCreationFailed:   return "Failed to create bindless VkDescriptorPool";
        case BindlessError::LayoutCreationFailed: return "Failed to create bindless VkDescriptorSetLayout";
        case BindlessError::SetAllocationFailed:  return "Failed to allocate bindless VkDescriptorSet";
        case BindlessError::FallbackUploadFailed: return "Failed to upload BindlessHeap fallback textures";
        case BindlessError::CapacityExceeded:     return "BindlessHeap texture/cubemap capacity exceeded";
    }
    return "Unknown BindlessHeap Error";
}

BindlessHeap::BindlessHeap(PrivateToken) noexcept {}
BindlessHeap::~BindlessHeap() { Destroy(); }

BindlessHeap::BindlessHeap(BindlessHeap&& other) noexcept
    : m_context(other.m_context)
    , m_pool(other.m_pool)
    , m_layout(other.m_layout)
    , m_set(other.m_set)
    , m_maxTextures(other.m_maxTextures)
    , m_maxSamplers(other.m_maxSamplers)
    , m_maxCubemaps(other.m_maxCubemaps)
    , m_samplers(std::move(other.m_samplers))
    , m_fallbackImages(std::move(other.m_fallbackImages))
    , m_alloc(std::move(other.m_alloc))
    , m_descriptorUpdateMutex(std::move(other.m_descriptorUpdateMutex)) {
    other.m_context = nullptr;
    other.m_pool = VK_NULL_HANDLE;
    other.m_layout = VK_NULL_HANDLE;
    other.m_set = VK_NULL_HANDLE;
    other.m_maxTextures = 0;
    other.m_maxSamplers = 0;
    other.m_maxCubemaps = 0;
}

BindlessHeap& BindlessHeap::operator=(BindlessHeap&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = other.m_context;
        m_pool = other.m_pool;
        m_layout = other.m_layout;
        m_set = other.m_set;
        m_maxTextures = other.m_maxTextures;
        m_maxSamplers = other.m_maxSamplers;
        m_maxCubemaps = other.m_maxCubemaps;
        m_samplers = std::move(other.m_samplers);
        m_fallbackImages = std::move(other.m_fallbackImages);
        m_alloc = std::move(other.m_alloc);
        m_descriptorUpdateMutex = std::move(other.m_descriptorUpdateMutex);

        other.m_context = nullptr;
        other.m_pool = VK_NULL_HANDLE;
        other.m_layout = VK_NULL_HANDLE;
        other.m_set = VK_NULL_HANDLE;
        other.m_maxTextures = 0;
        other.m_maxSamplers = 0;
        other.m_maxCubemaps = 0;
    }
    return *this;
}

std::expected<std::unique_ptr<BindlessHeap>, BindlessError>
BindlessHeap::Create(const Context& context) noexcept {
    VPX_PROFILE_ZONE_COLOR("BindlessHeap::Create", ::vpx::profile_color::k_Pipeline);

    if (context.GetDevice() == VK_NULL_HANDLE) {
        return std::unexpected(BindlessError::InvalidContext);
    }

    auto heap = std::make_unique<BindlessHeap>(PrivateToken{});
    auto initRes = heap->InitInternal(context);
    if (!initRes.has_value()) {
        return std::unexpected(initRes.error());
    }
    return heap;
}

std::expected<void, BindlessError> BindlessHeap::InitInternal(const Context& context) noexcept {
    m_context = &context;
    const auto& gpuInfo = m_context->GetGpuInfo();

    constexpr uint32_t k_FallbackCount = static_cast<uint32_t>(FallbackTextureSlot::Count);
    constexpr uint32_t k_SamplerCount = static_cast<uint32_t>(SamplerPreset::Count);
    m_maxCubemaps = 64u;
    if (gpuInfo.maxBindlessTextures < k_FallbackCount + m_maxCubemaps ||
        gpuInfo.maxBindlessSamplers < k_SamplerCount) {
        VPX_LOG_ERROR(RHI, "BindlessHeap hardware limits too small (textures: {}, samplers: {})",
                      gpuInfo.maxBindlessTextures, gpuInfo.maxBindlessSamplers);
        return std::unexpected(BindlessError::CapacityExceeded);
    }
    m_maxTextures = gpuInfo.maxBindlessTextures - m_maxCubemaps;
    m_maxSamplers = gpuInfo.maxBindlessSamplers;

    m_alloc = std::make_unique<BindlessSlotAllocator>();
    m_alloc->Reset(m_maxTextures, k_FallbackCount, m_maxCubemaps);
    m_descriptorUpdateMutex = std::make_unique<std::mutex>();

    VkDevice device = m_context->GetDevice();

    // 1. Create Descriptor Pool (UPDATE_AFTER_BIND)
    const std::array<VkDescriptorPoolSize, 2> poolSizes = {{
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, m_maxTextures + m_maxCubemaps },
        { VK_DESCRIPTOR_TYPE_SAMPLER,       m_maxSamplers }
    }};
    VkDescriptorPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
        .maxSets = 1,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data()
    };
    VkResult poolRes = vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_pool);
    VPX_VK_CHECK(poolRes, "vkCreateDescriptorPool (BindlessHeap)");
    if (poolRes != VK_SUCCESS) {
        return std::unexpected(BindlessError::PoolCreationFailed);
    }
    SetDebugObjectName(device, VK_OBJECT_TYPE_DESCRIPTOR_POOL, m_pool, "BindlessHeap_DescriptorPool");

    // 2. Create Set 0 Layout (Decoupled g_textures[], g_samplers[16], g_cubemaps[])
    const std::array<VkDescriptorSetLayoutBinding, 3> bindings = {{
        {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .descriptorCount = m_maxTextures,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT
        },
        {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
            .descriptorCount = m_maxSamplers,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT
        },
        {
            .binding = 2,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .descriptorCount = m_maxCubemaps,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT
        }
    }};

    const std::array<VkDescriptorBindingFlags, 3> bindingFlags = {{
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
            VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT,
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
            VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT
    }};

    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        .bindingCount = static_cast<uint32_t>(bindingFlags.size()),
        .pBindingFlags = bindingFlags.data()
    };
    VkDescriptorSetLayoutCreateInfo layoutInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = &flagsInfo,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
        .bindingCount = static_cast<uint32_t>(bindings.size()),
        .pBindings = bindings.data()
    };
    VkResult layoutRes = vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_layout);
    VPX_VK_CHECK(layoutRes, "vkCreateDescriptorSetLayout (BindlessHeap)");
    if (layoutRes != VK_SUCCESS) {
        return std::unexpected(BindlessError::LayoutCreationFailed);
    }
    SetDebugObjectName(device, VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, m_layout, "BindlessHeap_Set0_Layout");

    // 3. Allocate Single Global Set 0
    VkDescriptorSetAllocateInfo allocInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = m_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &m_layout
    };
    VkResult allocRes = vkAllocateDescriptorSets(device, &allocInfo, &m_set);
    VPX_VK_CHECK(allocRes, "vkAllocateDescriptorSets (BindlessHeap)");
    if (allocRes != VK_SUCCESS) {
        return std::unexpected(BindlessError::SetAllocationFailed);
    }
    SetDebugObjectName(device, VK_OBJECT_TYPE_DESCRIPTOR_SET, m_set, "BindlessHeap_Set0");

    // 4. Populate Canonical Samplers & Permanent Fallback Textures (Slots 0..4)
    if (auto sampRes = CreateSamplers(); !sampRes.has_value()) {
        return sampRes;
    }
    if (auto fbRes = CreateAndUploadFallbacks(); !fbRes.has_value()) {
        return fbRes;
    }

    VPX_LOG_INFO(RHI, "BindlessHeap initialized: {} texture slots ({} fallbacks), {} samplers, {} cubemap slots",
                 m_maxTextures, static_cast<uint32_t>(FallbackTextureSlot::Count),
                 static_cast<uint32_t>(SamplerPreset::Count), m_maxCubemaps);

    return {};
}

std::expected<void, BindlessError> BindlessHeap::CreateSamplers() noexcept {
    const bool hasMinmax = m_context->GetGpuInfo().r32FloatFilterMinmax;
    const std::array<SamplerCreateInfo, static_cast<size_t>(SamplerPreset::Count)> infos = {{
        { .context = m_context, .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
          .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR, .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
          .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT, .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
          .maxAnisotropy = 16.0f, .debugName = "Sampler_LinearRepeatAniso16" },
        { .context = m_context, .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
          .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          .maxAnisotropy = 16.0f, .debugName = "Sampler_LinearClampAniso16" },
        { .context = m_context, .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
          .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR, .addressModeU = VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
          .addressModeV = VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT, .addressModeW = VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
          .maxAnisotropy = 16.0f, .debugName = "Sampler_LinearMirrorAniso16" },
        { .context = m_context, .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
          .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST, .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
          .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT, .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
          .maxAnisotropy = 1.0f, .debugName = "Sampler_NearestRepeat" },
        { .context = m_context, .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
          .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          .maxAnisotropy = 1.0f, .maxLod = 0.0f, .debugName = "Sampler_LinearClampNoMips" },
        { .context = m_context,
          .magFilter = hasMinmax ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
          .minFilter = hasMinmax ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
          .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
          .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
          .maxAnisotropy = 1.0f,
          .reductionMode = hasMinmax ? VK_SAMPLER_REDUCTION_MODE_MIN : VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
          .debugName = "Sampler_MinReductionClamp" }
    }};

    std::array<VkDescriptorImageInfo, static_cast<size_t>(SamplerPreset::Count)> imageInfos{};
    for (size_t i = 0; i < infos.size(); ++i) {
        auto sampRes = Sampler::Create(infos[i]);
        if (!sampRes.has_value()) {
            return std::unexpected(BindlessError::FallbackUploadFailed);
        }
        m_samplers[i] = std::move(sampRes.value());
        imageInfos[i] = VkDescriptorImageInfo{
            .sampler = m_samplers[i]->GetHandle(),
            .imageView = VK_NULL_HANDLE,
            .imageLayout = VK_IMAGE_LAYOUT_UNDEFINED
        };
    }

    VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = m_set,
        .dstBinding = 1,
        .dstArrayElement = 0,
        .descriptorCount = static_cast<uint32_t>(imageInfos.size()),
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
        .pImageInfo = imageInfos.data()
    };
    vkUpdateDescriptorSets(m_context->GetDevice(), 1, &write, 0, nullptr);
    return {};
}

std::expected<void, BindlessError> BindlessHeap::CreateAndUploadFallbacks() noexcept {
    constexpr size_t k_FallbackCount = static_cast<size_t>(FallbackTextureSlot::Count);

    struct FallbackDef {
        uint32_t width = 1;
        uint32_t height = 1;
        VkFormat format = VK_FORMAT_R8G8B8A8_SRGB;
        const char* name = "";
    };
    const std::array<FallbackDef, k_FallbackCount> defs = {{
        { 1, 1, VK_FORMAT_R8G8B8A8_SRGB,  "Fallback_DefaultWhiteSrgb" },
        { 1, 1, VK_FORMAT_R8G8B8A8_UNORM, "Fallback_DefaultNormalUnorm" },
        { 1, 1, VK_FORMAT_R8G8B8A8_UNORM, "Fallback_DefaultOrmUnorm" },
        { 1, 1, VK_FORMAT_R8G8B8A8_SRGB,  "Fallback_DefaultBlackSrgb" },
        { 8, 8, VK_FORMAT_R8G8B8A8_SRGB,  "Fallback_ErrorCheckerboard" }
    }};

    // Build contiguous staging pixel payload (aligned to 16 bytes per image)
    std::vector<uint8_t> stagingBytes(4 * 16 + 8 * 8 * 4, 0);
    constexpr std::array<uint8_t, 4> k_White  = { 255, 255, 255, 255 };
    constexpr std::array<uint8_t, 4> k_Normal = { 128, 128, 255, 255 };
    constexpr std::array<uint8_t, 4> k_Orm    = { 255, 255, 255, 255 };
    constexpr std::array<uint8_t, 4> k_Black  = { 0,   0,   0,   255 };

    std::memcpy(stagingBytes.data() + 0,  k_White.data(),  4);
    std::memcpy(stagingBytes.data() + 16, k_Normal.data(), 4);
    std::memcpy(stagingBytes.data() + 32, k_Orm.data(),    4);
    std::memcpy(stagingBytes.data() + 48, k_Black.data(),  4);

    constexpr size_t k_CheckerOffset = 64;
    for (uint32_t y = 0; y < 8; ++y) {
        for (uint32_t x = 0; x < 8; ++x) {
            const bool magenta = ((x ^ y) & 1u) == 0u;
            uint8_t* px = stagingBytes.data() + k_CheckerOffset + (y * 8 + x) * 4;
            px[0] = magenta ? 255 : 0;
            px[1] = 0;
            px[2] = magenta ? 255 : 0;
            px[3] = 255;
        }
    }
    const std::array<size_t, k_FallbackCount> offsets = { 0, 16, 32, 48, k_CheckerOffset };

    for (size_t i = 0; i < k_FallbackCount; ++i) {
        auto imgRes = Image::Create({
            .context = m_context,
            .width = defs[i].width,
            .height = defs[i].height,
            .mipLevels = 1,
            .format = defs[i].format,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .debugName = defs[i].name
        });
        if (!imgRes.has_value()) {
            return std::unexpected(BindlessError::FallbackUploadFailed);
        }
        m_fallbackImages[i] = std::move(imgRes.value());
    }

    auto stagingRes = Buffer::Create({
        .context = m_context,
        .size = stagingBytes.size(),
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .memoryType = BufferMemoryType::Upload,
        .debugName = "BindlessHeap_FallbackStaging"
    });
    if (!stagingRes.has_value()) {
        return std::unexpected(BindlessError::FallbackUploadFailed);
    }
    stagingRes.value()->Upload(std::span<const uint8_t>(stagingBytes));

    VkDevice device = m_context->GetDevice();
    const uint32_t graphicsFamily = m_context->GetQueueFamilies().graphics.value();

    auto submitRes = ImmediateSubmit(
        *m_context,
        m_context->GetGraphicsQueue(),
        graphicsFamily,
        "BindlessHeap_FallbackUpload",
        [&](VkCommandBuffer cmd) noexcept {
            // Barrier: fallback images, UNDEFINED -> TRANSFER_DST_OPTIMAL, prepare for staging buffer copy
            std::array<VkImageMemoryBarrier2, k_FallbackCount> toDst{};
            for (size_t i = 0; i < k_FallbackCount; ++i) {
                toDst[i] = MakeImageBarrier(
                    m_fallbackImages[i]->GetHandle(),
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_NONE,
                    VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT
                );
            }
            CmdImageBarriers(cmd, toDst);

            for (size_t i = 0; i < k_FallbackCount; ++i) {
                VkBufferImageCopy2 region{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
                    .bufferOffset = offsets[i],
                    .imageSubresource = VkImageSubresourceLayers{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                    .imageExtent = VkExtent3D{ defs[i].width, defs[i].height, 1u }
                };
                VkCopyBufferToImageInfo2 copyInfo{
                    .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
                    .srcBuffer = stagingRes.value()->GetHandle(),
                    .dstImage = m_fallbackImages[i]->GetHandle(),
                    .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    .regionCount = 1,
                    .pRegions = &region
                };
                vkCmdCopyBufferToImage2(cmd, &copyInfo);
            }

            // Barrier: fallback images, TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL, expose uploaded texels to shaders
            std::array<VkImageMemoryBarrier2, k_FallbackCount> toRead{};
            for (size_t i = 0; i < k_FallbackCount; ++i) {
                toRead[i] = MakeImageBarrier(
                    m_fallbackImages[i]->GetHandle(),
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
                );
            }
            CmdImageBarriers(cmd, toRead);
        }
    );
    if (!submitRes.has_value()) {
        return std::unexpected(BindlessError::FallbackUploadFailed);
    }

    std::array<VkDescriptorImageInfo, k_FallbackCount> descInfos{};
    for (size_t i = 0; i < k_FallbackCount; ++i) {
        descInfos[i] = VkDescriptorImageInfo{
            .imageView = m_fallbackImages[i]->GetView(),
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
    }
    VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = m_set,
        .dstBinding = 0,
        .dstArrayElement = 0,
        .descriptorCount = static_cast<uint32_t>(descInfos.size()),
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .pImageInfo = descInfos.data()
    };
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
    return {};
}

std::expected<TextureHandle, BindlessError>
BindlessHeap::RegisterView(VkImageView view, bool isCubemap) noexcept {
    if (!m_context || !m_alloc || !m_descriptorUpdateMutex || view == VK_NULL_HANDLE) {
        return std::unexpected(BindlessError::InvalidContext);
    }

    auto slotRes = m_alloc->Allocate(isCubemap);
    if (!slotRes.has_value()) {
        return std::unexpected(BindlessError::CapacityExceeded);
    }
    const TextureHandle handle = slotRes.value();

    const VkDescriptorImageInfo imgInfo{
        .imageView = view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    };
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = m_set,
        .dstBinding = isCubemap ? 2u : 0u,
        .dstArrayElement = handle.GetIndex(),
        .descriptorCount = 1u,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .pImageInfo = &imgInfo
    };
    {
        std::lock_guard<std::mutex> lock(*m_descriptorUpdateMutex);
        vkUpdateDescriptorSets(m_context->GetDevice(), 1u, &write, 0u, nullptr);
    }

    return handle;
}

std::expected<TextureHandle, BindlessError>
BindlessHeap::RegisterTexture(VkImageView imageView) noexcept {
    return RegisterView(imageView, false);
}

std::expected<TextureHandle, BindlessError>
BindlessHeap::RegisterCubemap(VkImageView cubemapView) noexcept {
    return RegisterView(cubemapView, true);
}

void BindlessHeap::ScheduleDestroy(
    TextureHandle handle,
    std::unique_ptr<Image> ownedImage,
    uint64_t retirementTimeline
) noexcept {
    if (m_alloc) {
        m_alloc->ScheduleDestroy(handle, std::move(ownedImage), retirementTimeline);
    }
}

void BindlessHeap::UnregisterImmediate(TextureHandle handle) noexcept {
    if (m_alloc) {
        m_alloc->UnregisterImmediate(handle);
    }
}

void BindlessHeap::CollectGarbage(uint64_t completedTimeline) noexcept {
    VPX_PROFILE_ZONE_COLOR("BindlessHeap::CollectGarbage", ::vpx::profile_color::k_Renderer);
    if (m_alloc) {
        m_alloc->CollectGarbage(completedTimeline);
    }
}

void BindlessHeap::Destroy() noexcept {
    if (!m_context || m_context->GetDevice() == VK_NULL_HANDLE) {
        return;
    }

    VkDevice device = m_context->GetDevice();
    if (m_alloc) {
        m_alloc->Clear();
        m_alloc.reset();
    }
    m_descriptorUpdateMutex.reset();
    for (auto& img : m_fallbackImages) {
        img.reset();
    }
    for (auto& samp : m_samplers) {
        samp.reset();
    }

    if (m_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device, m_pool, nullptr);
        m_pool = VK_NULL_HANDLE;
        m_set = VK_NULL_HANDLE;
    }
    if (m_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device, m_layout, nullptr);
        m_layout = VK_NULL_HANDLE;
    }
    m_maxTextures = 0;
    m_maxSamplers = 0;
    m_maxCubemaps = 0;
    m_context = nullptr;
}

} // namespace vpx::rhi
