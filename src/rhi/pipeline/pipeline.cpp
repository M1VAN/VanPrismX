#include "core/profiler.h"
#include "rhi/pipeline/pipeline.h"
#include "rhi/vulkan/vk_check.h"

#include <fstream>
#include <vector>

namespace vpx::rhi {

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

std::expected<VkShaderModule, PipelineError> Pipeline::CreateShaderModule(VkDevice device, const std::filesystem::path& path) noexcept {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        VPX_LOG_ERROR(RHI, "Failed to open SPIR-V file: {}", path.string());
        return std::unexpected(PipelineError::ShaderFileNotFound);
    }

    size_t fileSize = static_cast<size_t>(file.tellg());
    std::vector<uint32_t> buffer(fileSize / sizeof(uint32_t));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(buffer.data()), fileSize);
    file.close();

    VkShaderModuleCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = fileSize,
        .pCode = buffer.data()
    };

    VkShaderModule shaderModule = VK_NULL_HANDLE;
    VkResult res = vkCreateShaderModule(device, &createInfo, nullptr, &shaderModule);
    VPX_VK_CHECK(res, "vkCreateShaderModule");
    if (res != VK_SUCCESS) {
        return std::unexpected(PipelineError::ShaderModuleCreationFailed);
    }

    return shaderModule;
}

std::expected<std::unique_ptr<Pipeline>, PipelineError>
Pipeline::Create(const PipelineCreateInfo& info) noexcept {
    VPX_PROFILE_ZONE_COLOR("Pipeline::Create", ::vpx::profile_color::Pipeline); // Profile compilation time
    if (!info.context) {
        VPX_LOG_ERROR(RHI, "Pipeline::Create failed: Null context provided");
        return std::unexpected(PipelineError::InvalidContext);
    }

    auto pipeline = std::make_unique<Pipeline>(PrivateToken{});
    auto result = pipeline->InitInternal(info);
    if (!result.has_value()) {
        return std::unexpected(result.error());
    }

    return pipeline;
}

std::expected<void, PipelineError> Pipeline::InitInternal(const PipelineCreateInfo& info) noexcept {
    m_context = info.context;
    VkDevice device = m_context->GetDevice();

    // 1. Create Shader Modules
    auto meshModuleResult = CreateShaderModule(device, info.meshShaderPath);
    if (!meshModuleResult.has_value()) return std::unexpected(meshModuleResult.error());
    VkShaderModule meshModule = meshModuleResult.value();

    auto fragModuleResult = CreateShaderModule(device, info.fragmentShaderPath);
    if (!fragModuleResult.has_value()) {
        vkDestroyShaderModule(device, meshModule, nullptr);
        return std::unexpected(fragModuleResult.error());
    }
    VkShaderModule fragModule = fragModuleResult.value();

    VkShaderModule taskModule = VK_NULL_HANDLE;
    if (!info.taskShaderPath.empty()) {
        auto taskModuleResult = CreateShaderModule(device, info.taskShaderPath);
        if (taskModuleResult.has_value()) {
            taskModule = taskModuleResult.value();
        }
    }

    // 2. Setup Shader Stage Infos
    std::vector<VkPipelineShaderStageCreateInfo> shaderStages;

    if (taskModule != VK_NULL_HANDLE) {
        shaderStages.push_back(VkPipelineShaderStageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_TASK_BIT_EXT,
            .module = taskModule,
            .pName = "main"
        });
    }

    shaderStages.push_back(VkPipelineShaderStageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_MESH_BIT_EXT,
        .module = meshModule,
        .pName = "main"
    });

    shaderStages.push_back(VkPipelineShaderStageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
        .module = fragModule,
        .pName = "main"
    });

    // 3. Create Pipeline Layout (Push Constants)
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

    VkResult layoutRes = vkCreatePipelineLayout(device, &layoutInfo, nullptr, &m_pipelineLayout);
    VPX_VK_CHECK(layoutRes, "vkCreatePipelineLayout");
    if (layoutRes != VK_SUCCESS) {
        vkDestroyShaderModule(device, meshModule, nullptr);
        vkDestroyShaderModule(device, fragModule, nullptr);
        if (taskModule) vkDestroyShaderModule(device, taskModule, nullptr);
        return std::unexpected(PipelineError::PipelineLayoutCreationFailed);
    }

    // 4. Configure Dynamic States
    std::vector<VkDynamicState> dynamicStates = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };

    VkPipelineDynamicStateCreateInfo dynamicStateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
        .pDynamicStates = dynamicStates.data()
    };

    VkPipelineViewportStateCreateInfo viewportStateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1
    };

    // 5. Rasterization State
    VkPipelineRasterizationStateCreateInfo rasterInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = info.polygonMode,
        .cullMode = info.cullMode,
        .frontFace = info.frontFace,
        .lineWidth = 1.0f
    };

    // 6. Multisample State
    VkPipelineMultisampleStateCreateInfo multisampleInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT
    };

    // 7 . Depth Stencil State
    VkPipelineDepthStencilStateCreateInfo depthInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = info.depthTest ? VK_TRUE : VK_FALSE,
        .depthWriteEnable = info.depthWrite ? VK_TRUE : VK_FALSE,
        .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL
    };

    // 8. Color Blend State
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

    // 9. Vulkan 1.3 Dynamic Rendering Chain
    VkPipelineRenderingCreateInfo renderingInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &info.colorFormat,
        .depthAttachmentFormat = info.depthFormat
    };

    // 10. Assemble Mesh Graphics Pipeline (Zero vertex input)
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

    VkResult pipelineRes = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &m_pipeline);
    VPX_VK_CHECK(pipelineRes, "vkCreateGraphicsPipelines (Mesh Shader)");

    // 11. Destroy Temporary Shader Modules
    vkDestroyShaderModule(device, meshModule, nullptr);
    vkDestroyShaderModule(device, fragModule, nullptr);
    if (taskModule) vkDestroyShaderModule(device, taskModule, nullptr);

    if (pipelineRes != VK_SUCCESS) {
        return std::unexpected(PipelineError::PipelineCreationFailed);
    }

    VPX_LOG_INFO(RHI, "Created Vulkan 1.3 Mesh Shader Pipeline successfully");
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
