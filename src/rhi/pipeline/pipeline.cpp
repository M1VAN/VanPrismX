#include "rhi/pipeline/pipeline.h"

#include "core/profiler.h"
#include "rhi/pipeline/shader_module.h"
#include "rhi/vulkan/debug_utils.h"
#include "rhi/vulkan/vk_check.h"

#include <string>
#include <vector>

namespace vpx::rhi {

namespace {

[[nodiscard]] PipelineError MapShaderModuleError(ShaderModuleError err) noexcept {
    return (err == ShaderModuleError::FileNotFound)
        ? PipelineError::ShaderFileNotFound
        : PipelineError::ShaderModuleCreationFailed;
}

} // namespace

std::string_view PipelineErrorToString(PipelineError error) noexcept {
    switch (error) {
        case PipelineError::InvalidContext: return "Invalid Context Provided";
        case PipelineError::ShaderFileNotFound: return "Shader SPIR-V File Not Found";
        case PipelineError::ShaderModuleCreationFailed: return "VkShaderModule Creation Failed";
        case PipelineError::PipelineLayoutCreationFailed: return "VkPipelineLayout Creation Failed";
        case PipelineError::PipelineCreationFailed: return "VkPipeline (Mesh Shader) Creation Failed";
    }
    return "Unknown Pipeline Error";
}

Pipeline::Pipeline(PrivateToken) noexcept {}

Pipeline::Pipeline(Pipeline&& other) noexcept
    : m_context(other.m_context)
    , m_pipeline(other.m_pipeline)
    , m_pipelineLayout(other.m_pipelineLayout) {

    other.m_context = nullptr;
    other.m_pipeline = VK_NULL_HANDLE;
    other.m_pipelineLayout = VK_NULL_HANDLE;
}

Pipeline& Pipeline::operator=(Pipeline&& other) noexcept {
    if (this != &other) {
        Destroy();

        m_context = other.m_context;
        m_pipeline = other.m_pipeline;
        m_pipelineLayout = other.m_pipelineLayout;

        other.m_context = nullptr;
        other.m_pipeline = VK_NULL_HANDLE;
        other.m_pipelineLayout = VK_NULL_HANDLE;
    }
    return *this;
}

std::expected<std::unique_ptr<Pipeline>, PipelineError>
Pipeline::Create(const Context& context, const PipelineCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("Pipeline::Create", ::vpx::profile_color::k_Pipeline); // Profile compilation time
    if (context.GetDevice() == VK_NULL_HANDLE) {
        VPX_LOG_ERROR(RHI, "Pipeline::Create failed: Invalid context (null VkDevice)");
        return std::unexpected(PipelineError::InvalidContext);
    }

    auto pipeline = std::make_unique<Pipeline>(PrivateToken{});
    auto result = pipeline->InitInternal(context, info);
    if (!result.has_value()) {
        return std::unexpected(result.error());
    }

    return pipeline;
}

std::expected<void, PipelineError> Pipeline::InitInternal(const Context& context, const PipelineCreateInfo& info) noexcept {
    m_context = &context;
    VkDevice device = m_context->GetDevice();

    // 1. Create Shader Modules (RAII: destroyed automatically on scope exit)
    auto meshModuleResult = ShaderModule::Create(device, info.meshShaderPath);
    if (!meshModuleResult.has_value()) {
        return std::unexpected(MapShaderModuleError(meshModuleResult.error()));
    }
    ShaderModule meshModule = std::move(meshModuleResult.value());

    auto fragModuleResult = ShaderModule::Create(device, info.fragmentShaderPath);
    if (!fragModuleResult.has_value()) {
        return std::unexpected(MapShaderModuleError(fragModuleResult.error()));
    }
    ShaderModule fragModule = std::move(fragModuleResult.value());

    ShaderModule taskModule;
    if (!info.taskShaderPath.empty()) {
        auto taskModuleResult = ShaderModule::Create(device, info.taskShaderPath);
        if (!taskModuleResult.has_value()) {
            return std::unexpected(MapShaderModuleError(taskModuleResult.error()));
        }
        taskModule = std::move(taskModuleResult.value());
    }

    // 2. Setup Shader Stage Infos
    std::vector<VkPipelineShaderStageCreateInfo> shaderStages;
    shaderStages.reserve(3);

    if (taskModule.IsValid()) {
        shaderStages.push_back(VkPipelineShaderStageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_TASK_BIT_EXT,
            .module = taskModule.GetHandle(),
            .pName = "main"
        });
    }

    shaderStages.push_back(VkPipelineShaderStageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_MESH_BIT_EXT,
        .module = meshModule.GetHandle(),
        .pName = "main"
    });

    shaderStages.push_back(VkPipelineShaderStageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
        .module = fragModule.GetHandle(),
        .pName = "main"
    });

    if (auto layoutRes = CreatePipelineLayout(info); !layoutRes.has_value()) {
        return std::unexpected(layoutRes.error());
    }
    if (auto pipeRes = CreateGraphicsPipeline(info, shaderStages); !pipeRes.has_value()) {
        return std::unexpected(pipeRes.error());
    }

#ifndef NDEBUG
    if (!info.debugName.empty()) {
        SetDebugObjectName(device, VK_OBJECT_TYPE_PIPELINE, m_pipeline, info.debugName);
        const std::string layoutName = std::string(info.debugName) + "_Layout";
        SetDebugObjectName(device, VK_OBJECT_TYPE_PIPELINE_LAYOUT, m_pipelineLayout, layoutName);
    }
#endif

    VPX_LOG_INFO(RHI, "Created Vulkan 1.3 Mesh Shader Pipeline [{}] successfully", info.debugName);
    return {};
}

std::expected<void, PipelineError> Pipeline::CreatePipelineLayout(const PipelineCreateInfo& info) noexcept {
    VkPushConstantRange pushConstantRange{
        .stageFlags = info.pushConstantStages,
        .offset = 0,
        .size = info.pushConstantSize
    };

    VkPipelineLayoutCreateInfo layoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = (info.descriptorSetLayout != VK_NULL_HANDLE) ? 1u : 0u,
        .pSetLayouts = (info.descriptorSetLayout != VK_NULL_HANDLE) ? &info.descriptorSetLayout : nullptr,
        .pushConstantRangeCount = (info.pushConstantSize > 0) ? 1u : 0u,
        .pPushConstantRanges = (info.pushConstantSize > 0) ? &pushConstantRange : nullptr
    };

    VkResult layoutRes = vkCreatePipelineLayout(m_context->GetDevice(), &layoutInfo, nullptr, &m_pipelineLayout);
    VPX_VK_CHECK(layoutRes, "vkCreatePipelineLayout");
    if (layoutRes != VK_SUCCESS) {
        return std::unexpected(PipelineError::PipelineLayoutCreationFailed);
    }
    return {};
}

std::expected<void, PipelineError> Pipeline::CreateGraphicsPipeline(
    const PipelineCreateInfo& info,
    std::span<const VkPipelineShaderStageCreateInfo> shaderStages
) noexcept {
    constexpr VkDynamicState k_DynamicStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };

    VkPipelineDynamicStateCreateInfo dynamicStateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2u,
        .pDynamicStates = k_DynamicStates
    };

    VkPipelineViewportStateCreateInfo viewportStateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1
    };

    VkPipelineRasterizationStateCreateInfo rasterInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = info.polygonMode,
        .cullMode = info.cullMode,
        .frontFace = info.frontFace,
        .lineWidth = 1.0f
    };

    VkPipelineMultisampleStateCreateInfo multisampleInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT
    };

    VkPipelineDepthStencilStateCreateInfo depthInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = info.depthTest ? VK_TRUE : VK_FALSE,
        .depthWriteEnable = info.depthWrite ? VK_TRUE : VK_FALSE,
        .depthCompareOp = info.depthCompareOp
    };

    VkPipelineColorBlendAttachmentState colorBlendAttachment{
        .blendEnable = VK_FALSE,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT
    };

    VkPipelineColorBlendStateCreateInfo colorBlendInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &colorBlendAttachment
    };

    VkPipelineRenderingCreateInfo renderingInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &info.colorFormat,
        .depthAttachmentFormat = info.depthFormat
    };

    VkGraphicsPipelineCreateInfo pipelineInfo{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &renderingInfo,
        .stageCount = static_cast<uint32_t>(shaderStages.size()),
        .pStages = shaderStages.data(),
        .pVertexInputState = nullptr,   // Zero Vertex Input for Mesh Shaders
        .pInputAssemblyState = nullptr, // Zero Input Assembly for Mesh Shaders
        .pViewportState = &viewportStateInfo,
        .pRasterizationState = &rasterInfo,
        .pMultisampleState = &multisampleInfo,
        .pDepthStencilState = &depthInfo,
        .pColorBlendState = &colorBlendInfo,
        .pDynamicState = &dynamicStateInfo,
        .layout = m_pipelineLayout
    };

    VkResult pipelineRes = vkCreateGraphicsPipelines(
        m_context->GetDevice(), VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &m_pipeline
    );
    VPX_VK_CHECK(pipelineRes, "vkCreateGraphicsPipelines (Mesh Shader)");
    if (pipelineRes != VK_SUCCESS) {
        return std::unexpected(PipelineError::PipelineCreationFailed);
    }
    return {};
}

void Pipeline::Destroy() noexcept {
    if (!m_context) return;
    VkDevice device = m_context->GetDevice();

    if (m_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, m_pipeline, nullptr);
        m_pipeline = VK_NULL_HANDLE;
    }

    if (m_pipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
        m_pipelineLayout = VK_NULL_HANDLE;
    }

    m_context = nullptr;
}

} // End of namespace vpx::rhi
