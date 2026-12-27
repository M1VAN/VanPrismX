#include "rhi/pipeline/compute_pipeline.h"

#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/pipeline/shader_module.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/vk_check.h"

#include <string>
#include <vector>

namespace vpx::rhi {

namespace {

[[nodiscard]] ComputePipelineError MapShaderModuleError(ShaderModuleError err) noexcept {
    return (err == ShaderModuleError::FileNotFound)
        ? ComputePipelineError::ShaderFileNotFound
        : ComputePipelineError::ShaderModuleCreationFailed;
}

} // namespace

std::string_view ComputePipelineErrorToString(ComputePipelineError error) noexcept {
    switch (error) {
        case ComputePipelineError::ShaderFileNotFound: return "Compute Shader File Not Found";
        case ComputePipelineError::ShaderModuleCreationFailed: return "Compute Shader Module Creation Failed";
        case ComputePipelineError::PipelineLayoutCreationFailed: return "Compute Pipeline Layout Creation Failed";
        case ComputePipelineError::PipelineCreationFailed: return "Compute Pipeline Creation Failed";
        case ComputePipelineError::DescriptorSetLayoutCreationFailed: return "Compute Descriptor Set Layout Creation Failed";
    }
    return "Unknown ComputePipeline Error";
}

ComputePipeline::ComputePipeline(PrivateToken) noexcept {}

ComputePipeline::ComputePipeline(ComputePipeline&& other) noexcept
    : m_context(other.m_context)
    , m_ownedDescriptorSetLayout(other.m_ownedDescriptorSetLayout)
    , m_layout(other.m_layout)
    , m_pipeline(other.m_pipeline)
    , m_debugName(std::move(other.m_debugName)) {

    other.m_context = nullptr;
    other.m_ownedDescriptorSetLayout = VK_NULL_HANDLE;
    other.m_layout = VK_NULL_HANDLE;
    other.m_pipeline = VK_NULL_HANDLE;
}

ComputePipeline& ComputePipeline::operator=(ComputePipeline&& other) noexcept {
    if (this != &other) {
        Destroy();

        m_context = other.m_context;
        m_ownedDescriptorSetLayout = other.m_ownedDescriptorSetLayout;
        m_layout = other.m_layout;
        m_pipeline = other.m_pipeline;
        m_debugName = std::move(other.m_debugName);

        other.m_context = nullptr;
        other.m_ownedDescriptorSetLayout = VK_NULL_HANDLE;
        other.m_layout = VK_NULL_HANDLE;
        other.m_pipeline = VK_NULL_HANDLE;
    }
    return *this;
}

std::expected<std::unique_ptr<ComputePipeline>, ComputePipelineError>
ComputePipeline::Create(const Context& context, const ComputePipelineCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("ComputePipeline::Create", ::vpx::profile_color::k_Pipeline);

    auto pipeline = std::make_unique<ComputePipeline>(PrivateToken{});
    auto result = pipeline->InitInternal(context, info);
    if (!result.has_value()) {
        return std::unexpected(result.error());
    }

    return pipeline;
}

std::expected<void, ComputePipelineError>
ComputePipeline::InitInternal(const Context& context, const ComputePipelineCreateInfo& info) noexcept {
    m_context = &context;
    m_debugName = info.debugName;
    VkDevice device = m_context->GetDevice();

    // Create Compute Shader Module (RAII: destroyed automatically on scope exit)
    auto shaderModuleResult = ShaderModule::Create(device, info.shaderPath);
    if (!shaderModuleResult.has_value()) {
        return std::unexpected(MapShaderModuleError(shaderModuleResult.error()));
    }
    ShaderModule shaderModule = std::move(shaderModuleResult.value());

    // Create Descriptor Set Layouts
    std::vector<VkDescriptorSetLayout> allLayouts = info.externalDescriptorSetLayouts;

    if (!info.descriptorBindings.empty()) {
        VkDescriptorSetLayoutCreateInfo setLayoutInfo{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = info.usePushDescriptors
                ? VkDescriptorSetLayoutCreateFlags{VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR}
                : VkDescriptorSetLayoutCreateFlags{0},
            .bindingCount = static_cast<uint32_t>(info.descriptorBindings.size()),
            .pBindings = info.descriptorBindings.data()
        };

        VkResult layoutRes = vkCreateDescriptorSetLayout(device, &setLayoutInfo, nullptr, &m_ownedDescriptorSetLayout);
        VPX_VK_CHECK(layoutRes, "vkCreateDescriptorSetLayout (ComputePipeline)");
        if (layoutRes != VK_SUCCESS) {
            return std::unexpected(ComputePipelineError::DescriptorSetLayoutCreationFailed);
        }

#ifndef NDEBUG
        if (!m_debugName.empty()) {
            const std::string setLayoutName = m_debugName + "_DescSetLayout";
            SetDebugObjectName(device, VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, m_ownedDescriptorSetLayout, setLayoutName);
        }
#endif

        allLayouts.push_back(m_ownedDescriptorSetLayout);
    }

    // Create Pipeline Layout
    VkPushConstantRange pushConstantRange{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = info.pushConstantSize
    };

    VkPipelineLayoutCreateInfo layoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = static_cast<uint32_t>(allLayouts.size()),
        .pSetLayouts = allLayouts.empty() ? nullptr : allLayouts.data(),
        .pushConstantRangeCount = (info.pushConstantSize > 0) ? 1u : 0u,
        .pPushConstantRanges = (info.pushConstantSize > 0) ? &pushConstantRange : nullptr
    };

    VkResult res = vkCreatePipelineLayout(device, &layoutInfo, nullptr, &m_layout);
    VPX_VK_CHECK(res, "vkCreatePipelineLayout (Compute)");
    if (res != VK_SUCCESS) {
        if (m_ownedDescriptorSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, m_ownedDescriptorSetLayout, nullptr);
            m_ownedDescriptorSetLayout = VK_NULL_HANDLE;
        }
        return std::unexpected(ComputePipelineError::PipelineLayoutCreationFailed);
    }

    // Assemble Compute Pipeline (Using custom entryPoint)
    std::string entryPointStr(info.entryPoint);

    VkComputePipelineCreateInfo pipelineInfo{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = shaderModule.GetHandle(),
            .pName = entryPointStr.c_str(),
            .pSpecializationInfo = nullptr
        },
        .layout = m_layout,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = -1
    };

    res = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &m_pipeline);
    VPX_VK_CHECK(res, "vkCreateComputePipelines");

    if (res != VK_SUCCESS) {
        vkDestroyPipelineLayout(device, m_layout, nullptr);
        m_layout = VK_NULL_HANDLE;
        return std::unexpected(ComputePipelineError::PipelineCreationFailed);
    }

    // Debug Naming (Pipeline & PipelineLayout)
#ifndef NDEBUG
    if (!m_debugName.empty()) {
        SetDebugObjectName(device, VK_OBJECT_TYPE_PIPELINE, m_pipeline, m_debugName);
        const std::string layoutName = m_debugName + "_Layout";
        SetDebugObjectName(device, VK_OBJECT_TYPE_PIPELINE_LAYOUT, m_layout, layoutName);
    }
#endif

    VPX_LOG_INFO(RHI, "Created Compute Pipeline [{}]", m_debugName);
    return {};
}

void ComputePipeline::Destroy() noexcept {
    if (!m_context) return;
    VkDevice device = m_context->GetDevice();

    if (m_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, m_pipeline, nullptr);
        m_pipeline = VK_NULL_HANDLE;
    }

    if (m_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, m_layout, nullptr);
        m_layout = VK_NULL_HANDLE;
    }

    if (m_ownedDescriptorSetLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device, m_ownedDescriptorSetLayout, nullptr);
        m_ownedDescriptorSetLayout = VK_NULL_HANDLE;
    }

    m_context = nullptr;
}

} // End of namespace vpx::rhi
