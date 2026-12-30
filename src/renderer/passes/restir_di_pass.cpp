#include "renderer/passes/restir_di_pass.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/barriers.h"
#include "rhi/vulkan/immediate_submit.h"
#include "rhi/vulkan/vk_check.h"

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <utility>

namespace vpx::renderer {

namespace {

struct alignas(8) RestirPresamplePushConstants {
    uint64_t frameUniformsAddr = 0;
    uint64_t presampledLightsAddr = 0;
    uint32_t totalCandidates = 0;
    uint32_t _pad = 0;
};
static_assert(sizeof(RestirPresamplePushConstants) == 24u);

struct alignas(8) RestirInitialPushConstants {
    uint64_t frameUniformsAddr = 0;
    uint64_t presampledLightsAddr = 0;
    uint64_t outReservoirsAddr = 0;
    glm::uvec2 screenExtent{ 0, 0 };
    uint32_t _pad0 = 0;
    uint32_t _pad1 = 0;
};
static_assert(sizeof(RestirInitialPushConstants) == 40u);

struct alignas(8) RestirDuplicationPushConstants {
    glm::uvec2 screenExtent{ 0, 0 };
};
static_assert(sizeof(RestirDuplicationPushConstants) == 8u);

struct alignas(8) RestirReusePushConstants {
    uint64_t frameUniformsAddr = 0;
    uint64_t currReservoirsAddr = 0;
    uint64_t prevReservoirsAddr = 0;
    uint64_t outReservoirsAddr = 0;
    glm::uvec2 screenExtent{ 0, 0 };
    uint32_t reuseTexIndex = 0;
    uint32_t reuseTexSize = 254u;
    glm::ivec2 reuseOffset{ 0, 0 };
    uint32_t reuseTransform = 0;
    uint32_t historyValid = 0;
};
static_assert(sizeof(RestirReusePushConstants) == 64u);

[[nodiscard]] uint32_t NextPcg(uint32_t& state) noexcept {
    state = state * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

} // namespace

std::string_view RestirDiErrorToString(RestirDiError error) noexcept {
    switch (error) {
        case RestirDiError::InvalidExtent:              return "Invalid ReSTIR DI screen extent";
        case RestirDiError::PipelineCreationFailed:     return "Failed to create ReSTIR DI compute pipelines";
        case RestirDiError::ResourceCreationFailed:     return "Failed to allocate ReSTIR DI GPU buffers or images";
        case RestirDiError::UploadFailed:               return "Failed to upload Reciprocal Reuse textures";
        case RestirDiError::BindlessRegistrationFailed: return "Failed to register ReSTIR DI output in BindlessHeap";
    }
    return "Unknown RestirDiError";
}

std::vector<int8_t> GenerateReciprocalReuseTexture(uint32_t width, float sigma, uint32_t seed) noexcept {
    if (width < 2u || (width & 1u) != 0u || width > 254u) {
        return {};
    }

    const size_t totalPixels = static_cast<size_t>(width) * width;
    std::vector<uint32_t> linkGrid(totalPixels, 0u);
    for (uint32_t y = 0u; y < width; ++y) {
        for (uint32_t x = 0u; x < width; ++x) {
            // Pair adjacent horizontal pixels (2k, y) and (2k+1, y) with the same link ID.
            linkGrid[static_cast<size_t>(y) * width + x] = (y * (width / 2u)) + (x / 2u);
        }
    }

    // Kettunen et al. (NVIDIA Research 2026) Eq. 3: repeat count for target Gaussian spread sigma.
    const double s = std::max(static_cast<double>(sigma), 0.8);
    const double nSigmaD = (s * s) * 0.5 + 1.46 / s + 1.76 / (s * s) + 0.656 / (s * s * s) + 0.5;
    const uint32_t passes = std::max(1u, static_cast<uint32_t>(std::lround(nSigmaD)));

    uint32_t rng = seed;
    for (uint32_t p = 0u; p < passes; ++p) {
        const uint32_t offset = p & 1u;
        for (uint32_t by = 0u; by < width; by += 2u) {
            const uint32_t y0 = (by + offset) % width;
            const uint32_t y1 = (by + offset + 1u) % width;
            for (uint32_t bx = 0u; bx < width; bx += 2u) {
                const uint32_t x0 = (bx + offset) % width;
                const uint32_t x1 = (bx + offset + 1u) % width;

                uint32_t vals[4] = {
                    linkGrid[static_cast<size_t>(y0) * width + x0],
                    linkGrid[static_cast<size_t>(y0) * width + x1],
                    linkGrid[static_cast<size_t>(y1) * width + x0],
                    linkGrid[static_cast<size_t>(y1) * width + x1]
                };
                // Fisher-Yates shuffle on the 2x2 block
                for (int i = 3; i > 0; --i) {
                    const uint32_t j = NextPcg(rng) % static_cast<uint32_t>(i + 1);
                    std::swap(vals[i], vals[j]);
                }
                linkGrid[static_cast<size_t>(y0) * width + x0] = vals[0];
                linkGrid[static_cast<size_t>(y0) * width + x1] = vals[1];
                linkGrid[static_cast<size_t>(y1) * width + x0] = vals[2];
                linkGrid[static_cast<size_t>(y1) * width + x1] = vals[3];
            }
        }
    }

    const size_t pairCount = totalPixels / 2u;
    std::vector<uint32_t> firstPos(pairCount, UINT32_MAX);
    std::vector<int8_t> out(totalPixels * 2u, 0);
    const int32_t wSigned = static_cast<int32_t>(width);
    const int32_t halfW = wSigned / 2;

    for (uint32_t y = 0u; y < width; ++y) {
        for (uint32_t x = 0u; x < width; ++x) {
            const uint32_t flat = y * width + x;
            const uint32_t linkId = linkGrid[flat];
            if (firstPos[linkId] == UINT32_MAX) {
                firstPos[linkId] = flat;
            } else {
                const uint32_t flatA = firstPos[linkId];
                const int32_t xA = static_cast<int32_t>(flatA % width);
                const int32_t yA = static_cast<int32_t>(flatA / width);
                const int32_t xB = static_cast<int32_t>(x);
                const int32_t yB = static_cast<int32_t>(y);

                int32_t dx = xB - xA;
                int32_t dy = yB - yA;
                if (dx > halfW)       dx -= wSigned;
                else if (dx < -halfW) dx += wSigned;
                if (dy > halfW)       dy -= wSigned;
                else if (dy < -halfW) dy += wSigned;

                // Ensure strict involution even at exact half-width (-halfW == +halfW mod W)
                if (dx == -halfW) dx = halfW;
                if (dy == -halfW) dy = halfW;

                out[static_cast<size_t>(flatA) * 2u + 0u] = static_cast<int8_t>(dx);
                out[static_cast<size_t>(flatA) * 2u + 1u] = static_cast<int8_t>(dy);
                out[static_cast<size_t>(flat)  * 2u + 0u] = static_cast<int8_t>(-dx);
                out[static_cast<size_t>(flat)  * 2u + 1u] = static_cast<int8_t>(-dy);
            }
        }
    }
    return out;
}

RestirDiPass::RestirDiPass(PrivateToken) noexcept {}

RestirDiPass::RestirDiPass(RestirDiPass&& other) noexcept
    : m_context(std::exchange(other.m_context, nullptr))
    , m_bindlessHeap(std::exchange(other.m_bindlessHeap, nullptr))
    , m_debugName(std::move(other.m_debugName))
    , m_presamplePipeline(std::move(other.m_presamplePipeline))
    , m_initialPipeline(std::move(other.m_initialPipeline))
    , m_duplicationPipeline(std::move(other.m_duplicationPipeline))
    , m_reusePipeline(std::move(other.m_reusePipeline))
    , m_presampledLightsBuffer(std::move(other.m_presampledLightsBuffer))
    , m_reciprocalReuseImages(std::move(other.m_reciprocalReuseImages))
    , m_initialReservoirs(std::move(other.m_initialReservoirs))
    , m_historyReservoirs(std::move(other.m_historyReservoirs))
    , m_seedImages(std::move(other.m_seedImages))
    , m_duplicationImage(std::move(other.m_duplicationImage))
    , m_directRadianceImage(std::move(other.m_directRadianceImage))
    , m_duplicationHandle(std::exchange(other.m_duplicationHandle, {}))
    , m_directRadianceHandle(std::exchange(other.m_directRadianceHandle, {}))
    , m_width(std::exchange(other.m_width, 0u))
    , m_height(std::exchange(other.m_height, 0u))
    , m_pingPong(std::exchange(other.m_pingPong, 0u))
    , m_historyValid(std::exchange(other.m_historyValid, false))
    , m_seedInitialized(std::exchange(other.m_seedInitialized, false)) {}

RestirDiPass& RestirDiPass::operator=(RestirDiPass&& other) noexcept {
    if (this != &other) {
        Destroy();
        m_context = std::exchange(other.m_context, nullptr);
        m_bindlessHeap = std::exchange(other.m_bindlessHeap, nullptr);
        m_debugName = std::move(other.m_debugName);
        m_presamplePipeline = std::move(other.m_presamplePipeline);
        m_initialPipeline = std::move(other.m_initialPipeline);
        m_duplicationPipeline = std::move(other.m_duplicationPipeline);
        m_reusePipeline = std::move(other.m_reusePipeline);
        m_presampledLightsBuffer = std::move(other.m_presampledLightsBuffer);
        m_reciprocalReuseImages = std::move(other.m_reciprocalReuseImages);
        m_initialReservoirs = std::move(other.m_initialReservoirs);
        m_historyReservoirs = std::move(other.m_historyReservoirs);
        m_seedImages = std::move(other.m_seedImages);
        m_duplicationImage = std::move(other.m_duplicationImage);
        m_directRadianceImage = std::move(other.m_directRadianceImage);
        m_duplicationHandle = std::exchange(other.m_duplicationHandle, {});
        m_directRadianceHandle = std::exchange(other.m_directRadianceHandle, {});
        m_width = std::exchange(other.m_width, 0u);
        m_height = std::exchange(other.m_height, 0u);
        m_pingPong = std::exchange(other.m_pingPong, 0u);
        m_historyValid = std::exchange(other.m_historyValid, false);
        m_seedInitialized = std::exchange(other.m_seedInitialized, false);
    }
    return *this;
}

std::expected<std::unique_ptr<RestirDiPass>, RestirDiError>
RestirDiPass::Create(
    const rhi::Context& context,
    rhi::BindlessHeap& bindlessHeap,
    const RestirDiPassCreateInfo& info
) noexcept {
    auto pass = std::make_unique<RestirDiPass>(PrivateToken{});
    if (auto res = pass->InitInternal(context, bindlessHeap, info); !res.has_value()) {
        return std::unexpected(res.error());
    }
    return pass;
}

void RestirDiPass::Destroy() noexcept {
    DestroyScreenResources();
    for (auto& img : m_reciprocalReuseImages) {
        img.reset();
    }
    m_presampledLightsBuffer.reset();
    m_reusePipeline.reset();
    m_duplicationPipeline.reset();
    m_initialPipeline.reset();
    m_presamplePipeline.reset();
    m_bindlessHeap = nullptr;
    m_context = nullptr;
}

void RestirDiPass::DestroyScreenResources() noexcept {
    if (m_bindlessHeap != nullptr) {
        if (m_directRadianceHandle.IsValid()) {
            m_bindlessHeap->UnregisterImmediate(m_directRadianceHandle);
            m_directRadianceHandle = {};
        }
        if (m_duplicationHandle.IsValid()) {
            m_bindlessHeap->UnregisterImmediate(m_duplicationHandle);
            m_duplicationHandle = {};
        }
    }
    m_directRadianceImage.reset();
    m_duplicationImage.reset();
    for (auto& img : m_seedImages) {
        img.reset();
    }
    for (auto& buf : m_historyReservoirs) {
        buf.reset();
    }
    m_initialReservoirs.reset();
    m_width = 0u;
    m_height = 0u;
    m_historyValid = false;
    m_seedInitialized = false;
}

std::expected<void, RestirDiError> RestirDiPass::InitInternal(
    const rhi::Context& context,
    rhi::BindlessHeap& bindlessHeap,
    const RestirDiPassCreateInfo& info
) noexcept {
    VPX_PROFILE_ZONE_COLOR("RestirDiPass::InitInternal", ::vpx::profile_color::k_Compute);
    if (info.width == 0u || info.height == 0u) {
        return std::unexpected(RestirDiError::InvalidExtent);
    }

    m_context = &context;
    m_bindlessHeap = &bindlessHeap;
    m_debugName = info.debugName;

    if (auto res = CreatePipelines(info); !res.has_value()) {
        return std::unexpected(res.error());
    }

    auto presampledRes = rhi::Buffer::Create({
        .context = m_context,
        .size = static_cast<size_t>(k_RestirPresampledCount) * sizeof(GpuPresampledLight),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = "RestirDi_PresampledLights"
    });
    if (!presampledRes.has_value()) {
        return std::unexpected(RestirDiError::ResourceCreationFailed);
    }
    m_presampledLightsBuffer = std::move(presampledRes.value());

    if (auto res = CreateReciprocalReuseTextures(); !res.has_value()) {
        return std::unexpected(res.error());
    }
    if (auto res = CreateScreenResources(info.width, info.height); !res.has_value()) {
        return std::unexpected(res.error());
    }

    VPX_LOG_INFO(Render, "Initialized RestirDiPass [{}] ({}x{}, 3 Reciprocal Reuse textures)",
                 m_debugName, m_width, m_height);
    return {};
}

std::expected<void, RestirDiError> RestirDiPass::CreatePipelines(
    const RestirDiPassCreateInfo& info
) noexcept {
    // Stage 1: Presample (Set 0 = BindlessHeap for HDRI cubemap, push constants only)
    const std::string presampleName = m_debugName + "_Presample";
    rhi::ComputePipelineCreateInfo presampleInfo{
        .shaderPath = info.shaderDir / "restir_di_presample.comp.spv",
        .entryPoint = "main",
        .usePushDescriptors = false,
        .externalDescriptorSetLayouts = (info.bindlessSetLayout != VK_NULL_HANDLE)
            ? std::vector<VkDescriptorSetLayout>{ info.bindlessSetLayout }
            : std::vector<VkDescriptorSetLayout>{},
        .pushConstantSize = sizeof(RestirPresamplePushConstants),
        .debugName = presampleName
    };
    auto presampleRes = rhi::ComputePipeline::Create(*m_context, presampleInfo);
    if (!presampleRes.has_value()) {
        return std::unexpected(RestirDiError::PipelineCreationFailed);
    }
    m_presamplePipeline = std::move(presampleRes.value());

    // Stage 2: Initial RIS (Set 0 = BindlessHeap, Set 1 = Push Descriptors: VisBuf, TLAS)
    const std::vector<VkDescriptorSetLayout> bindlessLayouts = (info.bindlessSetLayout != VK_NULL_HANDLE)
        ? std::vector<VkDescriptorSetLayout>{ info.bindlessSetLayout }
        : std::vector<VkDescriptorSetLayout>{};

    const std::string initialName = m_debugName + "_Initial";
    rhi::ComputePipelineCreateInfo initialInfo{
        .shaderPath = info.shaderDir / "restir_di_initial.comp.spv",
        .entryPoint = "main",
        .usePushDescriptors = true,
        .descriptorBindings = {
            { .binding = 0u, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT }
        },
        .externalDescriptorSetLayouts = bindlessLayouts,
        .pushConstantSize = sizeof(RestirInitialPushConstants),
        .debugName = initialName
    };
    auto initialRes = rhi::ComputePipeline::Create(*m_context, initialInfo);
    if (!initialRes.has_value()) {
        return std::unexpected(RestirDiError::PipelineCreationFailed);
    }
    m_initialPipeline = std::move(initialRes.value());

    // Stage 3: LDS Duplication Map (Set 0 = Push Descriptors: PrevSeed, OutDup)
    const std::string dupName = m_debugName + "_Duplication";
    rhi::ComputePipelineCreateInfo dupInfo{
        .shaderPath = info.shaderDir / "restir_di_duplication.comp.spv",
        .entryPoint = "main",
        .usePushDescriptors = true,
        .descriptorBindings = {
            { .binding = 0u, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT }
        },
        .pushConstantSize = sizeof(RestirDuplicationPushConstants),
        .debugName = dupName
    };
    auto dupRes = rhi::ComputePipeline::Create(*m_context, dupInfo);
    if (!dupRes.has_value()) {
        return std::unexpected(RestirDiError::PipelineCreationFailed);
    }
    m_duplicationPipeline = std::move(dupRes.value());

    // Stage 4: Temporal + 2-Stage Spatial Reuse (Set 0 = BindlessHeap, Set 1 = Push Descriptors)
    const std::string reuseName = m_debugName + "_Reuse";
    rhi::ComputePipelineCreateInfo reuseInfo{
        .shaderPath = info.shaderDir / "restir_di_reuse.comp.spv",
        .entryPoint = "main",
        .usePushDescriptors = true,
        .descriptorBindings = {
            { .binding = 0u, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 2u, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 3u, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 4u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 5u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT }
        },
        .externalDescriptorSetLayouts = bindlessLayouts,
        .pushConstantSize = sizeof(RestirReusePushConstants),
        .debugName = reuseName
    };
    auto reuseRes = rhi::ComputePipeline::Create(*m_context, reuseInfo);
    if (!reuseRes.has_value()) {
        return std::unexpected(RestirDiError::PipelineCreationFailed);
    }
    m_reusePipeline = std::move(reuseRes.value());
    return {};
}

std::expected<void, RestirDiError> RestirDiPass::CreateReciprocalReuseTextures() noexcept {
    std::array<std::vector<int8_t>, 3> texData;
    size_t totalBytes = 0u;
    std::array<size_t, 3> offsets{};
    for (size_t i = 0u; i < 3u; ++i) {
        texData[i] = GenerateReciprocalReuseTexture(
            k_ReciprocalReuseTexSizes[i], 10.0f, 0x51A7C0DEu + static_cast<uint32_t>(i) * 7919u
        );
        offsets[i] = totalBytes;
        totalBytes += texData[i].size();

        static constexpr std::array<std::string_view, 3> k_ReuseNames = {
            "RestirDi_ReciprocalReuseTex_254",
            "RestirDi_ReciprocalReuseTex_230",
            "RestirDi_ReciprocalReuseTex_210"
        };
        auto imgRes = rhi::Image::Create({
            .context = m_context,
            .width = k_ReciprocalReuseTexSizes[i],
            .height = k_ReciprocalReuseTexSizes[i],
            .mipLevels = 1u,
            .format = VK_FORMAT_R8G8_SINT,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .debugName = k_ReuseNames[i]
        });
        if (!imgRes.has_value()) {
            return std::unexpected(RestirDiError::ResourceCreationFailed);
        }
        m_reciprocalReuseImages[i] = std::move(imgRes.value());
    }

    auto stagingRes = rhi::Buffer::Create({
        .context = m_context,
        .size = totalBytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .memoryType = rhi::BufferMemoryType::Upload,
        .debugName = "RestirDi_ReciprocalReuseStaging"
    });
    if (!stagingRes.has_value()) {
        return std::unexpected(RestirDiError::ResourceCreationFailed);
    }
    for (size_t i = 0u; i < 3u; ++i) {
        stagingRes.value()->Upload(std::span<const int8_t>(texData[i]), offsets[i]);
    }

    auto submitRes = rhi::ImmediateSubmit(
        *m_context,
        m_context->GetGraphicsQueue(),
        m_context->GetQueueFamilies().graphics.value(),
        "RestirDi_ReuseTexUpload",
        [&](VkCommandBuffer cmd) noexcept {
            std::array<VkImageMemoryBarrier2, 3> preBarriers{};
            for (size_t i = 0u; i < 3u; ++i) {
                preBarriers[i] = rhi::MakeImageBarrier(
                    m_reciprocalReuseImages[i]->GetHandle(),
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
                );
            }
            rhi::CmdImageBarriers(cmd, preBarriers);

            for (size_t i = 0u; i < 3u; ++i) {
                const uint32_t w = k_ReciprocalReuseTexSizes[i];
                const VkBufferImageCopy2 region{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
                    .bufferOffset = offsets[i],
                    .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1u },
                    .imageExtent = { w, w, 1u }
                };
                const VkCopyBufferToImageInfo2 copyInfo{
                    .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
                    .srcBuffer = stagingRes.value()->GetHandle(),
                    .dstImage = m_reciprocalReuseImages[i]->GetHandle(),
                    .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    .regionCount = 1u,
                    .pRegions = &region
                };
                vkCmdCopyBufferToImage2(cmd, &copyInfo);
            }

            std::array<VkImageMemoryBarrier2, 3> postBarriers{};
            for (size_t i = 0u; i < 3u; ++i) {
                postBarriers[i] = rhi::MakeImageBarrier(
                    m_reciprocalReuseImages[i]->GetHandle(),
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
                );
            }
            rhi::CmdImageBarriers(cmd, postBarriers);
        }
    );
    if (!submitRes.has_value()) {
        return std::unexpected(RestirDiError::UploadFailed);
    }
    return {};
}

std::expected<void, RestirDiError> RestirDiPass::CreateScreenResources(uint32_t width, uint32_t height) noexcept {
    const size_t pixelCount = static_cast<size_t>(width) * height;
    const size_t reservoirBytes = pixelCount * sizeof(GpuDiReservoir);

    auto initBuf = rhi::Buffer::Create({
        .context = m_context,
        .size = reservoirBytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = rhi::BufferMemoryType::DeviceLocal,
        .debugName = "RestirDi_InitialReservoirs"
    });
    if (!initBuf.has_value()) {
        return std::unexpected(RestirDiError::ResourceCreationFailed);
    }
    m_initialReservoirs = std::move(initBuf.value());

    for (size_t i = 0u; i < 2u; ++i) {
        auto histBuf = rhi::Buffer::Create({
            .context = m_context,
            .size = reservoirBytes,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            .memoryType = rhi::BufferMemoryType::DeviceLocal,
            .debugName = (i == 0u) ? "RestirDi_HistoryReservoirs_0" : "RestirDi_HistoryReservoirs_1"
        });
        auto seedImg = rhi::Image::Create({
            .context = m_context,
            .width = width,
            .height = height,
            .mipLevels = 1u,
            .format = VK_FORMAT_R32_UINT,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            .debugName = (i == 0u) ? "RestirDi_SeedBuffer_0" : "RestirDi_SeedBuffer_1"
        });
        if (!histBuf.has_value() || !seedImg.has_value()) {
            return std::unexpected(RestirDiError::ResourceCreationFailed);
        }
        m_historyReservoirs[i] = std::move(histBuf.value());
        m_seedImages[i] = std::move(seedImg.value());
    }

    auto dupImg = rhi::Image::Create({
        .context = m_context,
        .width = width,
        .height = height,
        .mipLevels = 1u,
        .format = VK_FORMAT_R8_UNORM,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .debugName = "RestirDi_DuplicationMap"
    });
    auto radImg = rhi::Image::Create({
        .context = m_context,
        .width = width,
        .height = height,
        .mipLevels = 1u,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .debugName = "RestirDi_DirectRadiance"
    });
    if (!dupImg.has_value() || !radImg.has_value()) {
        return std::unexpected(RestirDiError::ResourceCreationFailed);
    }
    m_duplicationImage = std::move(dupImg.value());
    m_directRadianceImage = std::move(radImg.value());

    auto dupReg = m_bindlessHeap->RegisterTexture(m_duplicationImage->GetView());
    if (!dupReg.has_value()) {
        return std::unexpected(RestirDiError::BindlessRegistrationFailed);
    }
    m_duplicationHandle = dupReg.value();

    auto radReg = m_bindlessHeap->RegisterTexture(m_directRadianceImage->GetView());
    if (!radReg.has_value()) {
        m_bindlessHeap->UnregisterImmediate(m_duplicationHandle);
        m_duplicationHandle = {};
        return std::unexpected(RestirDiError::BindlessRegistrationFailed);
    }
    m_directRadianceHandle = radReg.value();

    m_width = width;
    m_height = height;
    m_pingPong = 0u;
    m_historyValid = false;
    m_seedInitialized = false;
    return {};
}

std::expected<void, RestirDiError> RestirDiPass::Resize(uint32_t width, uint32_t height) noexcept {
    if (width == 0u || height == 0u) {
        return std::unexpected(RestirDiError::InvalidExtent);
    }
    if (width == m_width && height == m_height) {
        return {};
    }
    DestroyScreenResources();
    return CreateScreenResources(width, height);
}

void RestirDiPass::Execute(VkCommandBuffer cmd, const RestirDiExecuteParams& params) noexcept {
    VPX_PROFILE_ZONE_COLOR("RestirDiPass::Execute", ::vpx::profile_color::k_Compute);
    if (!m_presamplePipeline || !m_initialReservoirs || !m_directRadianceImage || !m_duplicationImage ||
        !m_historyReservoirs[0] || !m_historyReservoirs[1] || !m_seedImages[0] || !m_seedImages[1] ||
        params.tlas == VK_NULL_HANDLE ||
        params.screenExtent.width == 0u || params.screenExtent.height == 0u ||
        params.screenExtent.width != m_width || params.screenExtent.height != m_height) {
        return;
    }

    const uint32_t prevSlot = m_pingPong;
    const uint32_t currSlot = 1u - m_pingPong;
    const uint32_t groupsX = (params.screenExtent.width + 7u) / 8u;
    const uint32_t groupsY = (params.screenExtent.height + 7u) / 8u;

    // Cross-frame WAR execution barriers against prior frame's compute reads of single-buffered/ping-pong buffers.
    rhi::CmdBufferBarrier(
        cmd, m_presampledLightsBuffer->GetHandle(),
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    );
    rhi::CmdBufferBarrier(
        cmd, m_initialReservoirs->GetHandle(),
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    );
    rhi::CmdBufferBarrier(
        cmd, m_historyReservoirs[currSlot]->GetHandle(),
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    );

    // -------------------------------------------------------------------------
    // Stage 1: Presample 128 x 1024 Emissive / HDRI Light Tiles
    // -------------------------------------------------------------------------
    {
        VPX_GPU_PROFILE_ZONE(params.gpuProfileCtx, cmd, "RestirDi_Presample");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_presamplePipeline->GetHandle());
        if (params.bindlessDescriptorSet != VK_NULL_HANDLE) {
            vkCmdBindDescriptorSets(
                cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_presamplePipeline->GetLayout(),
                0u, 1u, &params.bindlessDescriptorSet, 0u, nullptr
            );
        }
        const RestirPresamplePushConstants pc{
            .frameUniformsAddr = params.frameUniformsAddress,
            .presampledLightsAddr = m_presampledLightsBuffer->GetDeviceAddress(),
            .totalCandidates = k_RestirPresampledCount,
            ._pad = 0u
        };
        vkCmdPushConstants(cmd, m_presamplePipeline->GetLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (k_RestirPresampledCount + 63u) / 64u, 1u, 1u);
    }

    // Barrier: Presampled lights COMPUTE_WRITE -> COMPUTE_READ
    rhi::CmdBufferBarrier(
        cmd, m_presampledLightsBuffer->GetHandle(),
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    );

    // Ensure VisibilityBuffer is in SHADER_READ_ONLY_OPTIMAL if ShadowRayPass didn't already transition it
    if (!params.visBufferAlreadyShaderRead) {
        rhi::CmdImageBarrier(
            cmd, params.visibilityBuffer.GetImage(),
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        );
    }

    // Clear prevSeed on first frame after init/resize
    if (!m_seedInitialized) {
        rhi::CmdImageBarrier(
            cmd, m_seedImages[prevSlot]->GetHandle(),
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
        );
        const VkClearColorValue zeroClear{ .uint32 = { 0u, 0u, 0u, 0u } };
        const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        vkCmdClearColorImage(cmd, m_seedImages[prevSlot]->GetHandle(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroClear, 1u, &range);
        rhi::CmdImageBarrier(
            cmd, m_seedImages[prevSlot]->GetHandle(),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        );
        m_seedInitialized = true;
    }

    // -------------------------------------------------------------------------
    // Stage 2: Initial RIS (M=16) + 1 Inline RayQuery Visibility Ray
    // -------------------------------------------------------------------------
    {
        VPX_GPU_PROFILE_ZONE(params.gpuProfileCtx, cmd, "RestirDi_Initial");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_initialPipeline->GetHandle());
        vkCmdBindDescriptorSets(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_initialPipeline->GetLayout(),
            0u, 1u, &params.bindlessDescriptorSet, 0u, nullptr
        );

        const VkDescriptorImageInfo visInfo{
            .imageView = params.visibilityBuffer.GetImageView(),
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        const VkWriteDescriptorSetAccelerationStructureKHR asInfo{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
            .accelerationStructureCount = 1u,
            .pAccelerationStructures = &params.tlas
        };
        const std::array<VkWriteDescriptorSet, 2> writes = {{
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &visInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &asInfo, .dstBinding = 1u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR }
        }};
        vkCmdPushDescriptorSetKHR(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_initialPipeline->GetLayout(),
            1u, static_cast<uint32_t>(writes.size()), writes.data()
        );

        const RestirInitialPushConstants pc{
            .frameUniformsAddr = params.frameUniformsAddress,
            .presampledLightsAddr = m_presampledLightsBuffer->GetDeviceAddress(),
            .outReservoirsAddr = m_initialReservoirs->GetDeviceAddress(),
            .screenExtent = { params.screenExtent.width, params.screenExtent.height },
            ._pad0 = 0u,
            ._pad1 = 0u
        };
        vkCmdPushConstants(cmd, m_initialPipeline->GetLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, groupsX, groupsY, 1u);
    }

    // -------------------------------------------------------------------------
    // Stage 3: LDS-Tiled 17x17 Duplication Density Map (reads prevSlot seed)
    // -------------------------------------------------------------------------
    // Cross-frame WAR barrier: prior frame's Stage 4 / ResolvePass COMPUTE reads -> Stage 3 COMPUTE write.
    rhi::CmdImageBarrier(
        cmd, m_duplicationImage->GetHandle(),
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    );
    {
        VPX_GPU_PROFILE_ZONE(params.gpuProfileCtx, cmd, "RestirDi_Duplication");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_duplicationPipeline->GetHandle());
        const VkDescriptorImageInfo prevSeedInfo{
            .imageView = m_seedImages[prevSlot]->GetView(),
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        const VkDescriptorImageInfo dupOutInfo{
            .imageView = m_duplicationImage->GetView(),
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL
        };
        const std::array<VkWriteDescriptorSet, 2> writes = {{
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &prevSeedInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &dupOutInfo }
        }};
        vkCmdPushDescriptorSetKHR(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_duplicationPipeline->GetLayout(),
            0u, static_cast<uint32_t>(writes.size()), writes.data()
        );
        const RestirDuplicationPushConstants pc{ .screenExtent = { params.screenExtent.width, params.screenExtent.height } };
        vkCmdPushConstants(cmd, m_duplicationPipeline->GetLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, groupsX, groupsY, 1u);
    }

    // Barriers before Stage 4 Reuse:
    // - m_initialReservoirs: COMPUTE_WRITE -> COMPUTE_READ
    // - m_duplicationImage: GENERAL -> SHADER_READ_ONLY_OPTIMAL
    // - m_directRadianceImage: UNDEFINED -> GENERAL (WAR vs prior frame ResolvePass COMPUTE read)
    // - m_seedImages[currSlot]: UNDEFINED -> GENERAL (WAR vs prior frame Stage 3 COMPUTE read)
    rhi::CmdBufferBarrier(
        cmd, m_initialReservoirs->GetHandle(),
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    );
    const std::array<VkImageMemoryBarrier2, 3> preReuseImgBarriers = {{
        rhi::MakeImageBarrier(
            m_duplicationImage->GetHandle(),
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        ),
        rhi::MakeImageBarrier(
            m_directRadianceImage->GetHandle(),
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        ),
        rhi::MakeImageBarrier(
            m_seedImages[currSlot]->GetHandle(),
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        )
    }};
    rhi::CmdImageBarriers(cmd, preReuseImgBarriers);

    // -------------------------------------------------------------------------
    // Stage 4: Temporal + 2-Stage Spatial Reuse (Reciprocal -> Compatibility)
    // -------------------------------------------------------------------------
    {
        VPX_GPU_PROFILE_ZONE(params.gpuProfileCtx, cmd, "RestirDi_Reuse");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_reusePipeline->GetHandle());
        vkCmdBindDescriptorSets(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_reusePipeline->GetLayout(),
            0u, 1u, &params.bindlessDescriptorSet, 0u, nullptr
        );

        const uint32_t reuseIdx = params.frameCounter % 3u;
        const uint32_t reuseSize = k_ReciprocalReuseTexSizes[reuseIdx];
        uint32_t frameRng = params.frameCounter * 747796405u + 2891336453u;
        const int32_t offX = static_cast<int32_t>(NextPcg(frameRng) % reuseSize);
        const int32_t offY = static_cast<int32_t>(NextPcg(frameRng) % reuseSize);
        const uint32_t transform = NextPcg(frameRng) & 7u;

        const VkDescriptorImageInfo visInfo{
            .imageView = params.visibilityBuffer.GetImageView(),
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        const VkWriteDescriptorSetAccelerationStructureKHR asInfo{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
            .accelerationStructureCount = 1u,
            .pAccelerationStructures = &params.tlas
        };
        const VkDescriptorImageInfo dupInfo{
            .imageView = m_duplicationImage->GetView(),
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        const VkDescriptorImageInfo recTexInfo{
            .imageView = m_reciprocalReuseImages[reuseIdx]->GetView(),
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        const VkDescriptorImageInfo radOutInfo{
            .imageView = m_directRadianceImage->GetView(),
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL
        };
        const VkDescriptorImageInfo seedOutInfo{
            .imageView = m_seedImages[currSlot]->GetView(),
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL
        };
        const std::array<VkWriteDescriptorSet, 6> writes = {{
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &visInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &asInfo, .dstBinding = 1u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &dupInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &recTexInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &radOutInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &seedOutInfo }
        }};
        vkCmdPushDescriptorSetKHR(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_reusePipeline->GetLayout(),
            1u, static_cast<uint32_t>(writes.size()), writes.data()
        );

        const RestirReusePushConstants pc{
            .frameUniformsAddr = params.frameUniformsAddress,
            .currReservoirsAddr = m_initialReservoirs->GetDeviceAddress(),
            .prevReservoirsAddr = m_historyReservoirs[prevSlot]->GetDeviceAddress(),
            .outReservoirsAddr = m_historyReservoirs[currSlot]->GetDeviceAddress(),
            .screenExtent = { params.screenExtent.width, params.screenExtent.height },
            .reuseTexIndex = reuseIdx,
            .reuseTexSize = reuseSize,
            .reuseOffset = { offX, offY },
            .reuseTransform = transform,
            .historyValid = m_historyValid ? 1u : 0u
        };
        vkCmdPushConstants(cmd, m_reusePipeline->GetLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, groupsX, groupsY, 1u);
    }

    // Post-Reuse barriers:
    // - m_directRadianceImage: GENERAL -> SHADER_READ_ONLY_OPTIMAL (for ResolvePass)
    // - m_seedImages[currSlot]: GENERAL -> SHADER_READ_ONLY_OPTIMAL (for next frame's Duplication Map)
    // - m_historyReservoirs[currSlot]: COMPUTE_WRITE -> COMPUTE_READ (for next frame's Temporal Reuse)
    const std::array<VkImageMemoryBarrier2, 2> postReuseImgBarriers = {{
        rhi::MakeImageBarrier(
            m_directRadianceImage->GetHandle(),
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        ),
        rhi::MakeImageBarrier(
            m_seedImages[currSlot]->GetHandle(),
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        )
    }};
    rhi::CmdImageBarriers(cmd, postReuseImgBarriers);
    rhi::CmdBufferBarrier(
        cmd, m_historyReservoirs[currSlot]->GetHandle(),
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    );

    m_pingPong = currSlot;
    m_historyValid = true;
}

} // namespace vpx::renderer
