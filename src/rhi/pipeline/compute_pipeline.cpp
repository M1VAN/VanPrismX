#include "rhi/pipeline/compute_pipeline.h"
#include "core/logging.h"
#include "core/profiler.h"
#include "rhi/vulkan/vk_check.h"

#include <fstream>
#include <vector>

namespace vpx::rhi {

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

std::expected<VkShaderModule, ComputePipelineError>
ComputePipeline::CreateShaderModule(VkDevice device, const std::filesystem::path& path) noexcept {
    if (!std::filesystem::exists(path)) {
        VPX_LOG_ERROR(RHI, "Compute shader bytecode not found: {}", path.string());
        return std::unexpected(ComputePipelineError::ShaderFileNotFound);
    }

    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        VPX_LOG_ERROR(RHI, "Failed to open compute shader file: {}", path.string());
        return std::unexpected(ComputePipelineError::ShaderFileNotFound);
    }

    size_t fileSize = static_cast<size_t>(file.tellg());
    if (fileSize == 0 || fileSize % sizeof(uint32_t) != 0) {
        VPX_LOG_ERROR(RHI, "Invalid SPIR-V shader bytecode size: {} bytes in {}", fileSize, path.string());
        return std::unexpected(ComputePipelineError::ShaderModuleCreationFailed);
    }

    std::vector<uint32_t> buffer(fileSize / sizeof(uint32_t));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(fileSize));
    file.close();

    VkShaderModuleCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .codeSize = fileSize,
        .pCode = buffer.data()
    };

    VkShaderModule shaderModule = VK_NULL_HANDLE;
    VkResult res = vkCreateShaderModule(device, &createInfo, nullptr, &shaderModule);
    VPX_VK_CHECK(res, "vkCreateShaderModule (Compute)");
    if (res != VK_SUCCESS) {
        return std::unexpected(ComputePipelineError::ShaderModuleCreationFailed);
    }

    return shaderModule;
}

std::expected<std::unique_ptr<ComputePipeline>, ComputePipelineError>
ComputePipeline::Create(const Context& context, const ComputePipelineCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("ComputePipeline::Create", ::vpx::profile_color::Pipeline);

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

    // Create Compute Shader Module
    auto shaderModuleResult = CreateShaderModule(device, info.shaderPath);
    if (!shaderModuleResult.has_value()) {
        return std::unexpected(shaderModuleResult.error());
    }
    VkShaderModule shaderModule = shaderModuleResult.value();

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
        VPX_VK_CHECK(layoutRes, "vkCreateDescriptorSetLayout (ComputePipeline");
        if (layoutRes != VK_SUCCESS) {
            vkDestroyShaderModule(device, shaderModule, nullptr);
            return std::unexpected(ComputePipelineError::DescriptorSetLayoutCreationFailed);
        }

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
        vkDestroyShaderModule(device, shaderModule, nullptr);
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
            .module = shaderModule,
            .pName = entryPointStr.c_str(),
            .pSpecializationInfo = nullptr
        },
        .layout = m_layout,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = -1
    };

    res = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &m_pipeline);
    VPX_VK_CHECK(res, "vkCreateComputePipelines");

    // Deterministic Lifecycle: Destroy temporary shader module immediately
    vkDestroyShaderModule(device, shaderModule, nullptr);

    if (res != VK_SUCCESS) {
        vkDestroyPipelineLayout(device, m_layout, nullptr);
        m_layout = VK_NULL_HANDLE;
        return std::unexpected(ComputePipelineError::PipelineCreationFailed);
    }

    // Debug Naming (Pipeline & PipelineLayout)
    if (!m_debugName.empty() && vkSetDebugUtilsObjectNameEXT != nullptr) {
        VkDebugUtilsObjectNameInfoEXT nameInfo{
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
            .pNext = nullptr,
            .objectType = VK_OBJECT_TYPE_PIPELINE,
            .objectHandle = reinterpret_cast<uint64_t>(m_pipeline),
            .pObjectName = m_debugName.c_str()
        };
        vkSetDebugUtilsObjectNameEXT(device, &nameInfo);

        std::string layoutName = m_debugName + "_Layout";
        nameInfo.objectType = VK_OBJECT_TYPE_PIPELINE_LAYOUT;
        nameInfo.objectHandle = reinterpret_cast<uint64_t>(m_layout);
        nameInfo.pObjectName = layoutName.c_str();
        vkSetDebugUtilsObjectNameEXT(device, &nameInfo);
    }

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
