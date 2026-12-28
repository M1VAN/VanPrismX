#include "gpu_test_env.h"
#include "gpu_test_harness.h"

#include "rhi/pipeline/shader_module.h"
#include "rhi/resources/acceleration_structure.h"
#include "rhi/resources/buffer.h"
#include "rhi/vulkan/barriers.h"

#include <glm/glm.hpp>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <numbers>
#include <span>
#include <vector>

namespace {

using vpx::test::GpuTest;
using vpx::test::GpuTestHarness;

struct alignas(16) RayTestInput {
    glm::vec4 originAndTMin;
    glm::vec4 dirAndTMax;
};

struct alignas(16) RayTestOutput {
    uint32_t status = 0;
    uint32_t geometryIndex = 0;
    uint32_t primitiveIndex = 0;
    float hitT = -1.0f;
};

struct alignas(8) RayTestPushConstants {
    uint64_t inputsAddr = 0;
    uint64_t outputsAddr = 0;
    uint32_t rayCount = 0;
    uint32_t mode = 0;
};

static_assert(sizeof(RayTestInput) == 32, "RayTestInput ABI mismatch with Slang");
static_assert(sizeof(RayTestOutput) == 16, "RayTestOutput ABI mismatch with Slang");
static_assert(sizeof(RayTestPushConstants) == 24, "RayTestPushConstants ABI mismatch with Slang");

struct RtPipelineBundle {
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    void Destroy(VkDevice device) noexcept {
        if (pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
        if (pipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
            pipelineLayout = VK_NULL_HANDLE;
        }
        if (setLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
            setLayout = VK_NULL_HANDLE;
        }
    }
};

[[nodiscard]] RtPipelineBundle CreateTestRayQueryPipeline(const vpx::rhi::Context& ctx) {
    RtPipelineBundle bundle{};
    VkDevice device = ctx.GetDevice();

    const VkDescriptorSetLayoutBinding binding{
        .binding = 0u,
        .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
        .descriptorCount = 1u,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
    };
    const VkDescriptorSetLayoutCreateInfo setLayoutInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
        .bindingCount = 1u,
        .pBindings = &binding
    };
    if (vkCreateDescriptorSetLayout(device, &setLayoutInfo, nullptr, &bundle.setLayout) != VK_SUCCESS) {
        return bundle;
    }

    const VkPushConstantRange pcRange{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0u,
        .size = sizeof(RayTestPushConstants)
    };
    const VkPipelineLayoutCreateInfo layoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1u,
        .pSetLayouts = &bundle.setLayout,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges = &pcRange
    };
    if (vkCreatePipelineLayout(device, &layoutInfo, nullptr, &bundle.pipelineLayout) != VK_SUCCESS) {
        bundle.Destroy(device);
        return bundle;
    }

    const std::filesystem::path spvPath = std::filesystem::path(VPX_TEST_SHADER_DIR) / "test_ray_query.comp.spv";
    auto shaderRes = vpx::rhi::ShaderModule::Create(device, spvPath, "TestRayQueryShader");
    if (!shaderRes.has_value()) {
        bundle.Destroy(device);
        return bundle;
    }

    const VkComputePipelineCreateInfo pipeInfo{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = shaderRes->GetHandle(),
            .pName = "main"
        },
        .layout = bundle.pipelineLayout
    };
    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1u, &pipeInfo, nullptr, &bundle.pipeline) != VK_SUCCESS) {
        bundle.Destroy(device);
    }
    return bundle;
}

[[nodiscard]] std::unique_ptr<vpx::rhi::AccelerationStructure> BuildTestBlas(
    const vpx::rhi::Context& ctx,
    const std::vector<glm::vec3>& vertices,
    const std::vector<uint32_t>& indices,
    uint32_t opaqueTriCount,
    uint32_t maskTriCount,
    bool allowCompaction,
    std::unique_ptr<vpx::rhi::Buffer>& outVertexBuf,
    std::unique_ptr<vpx::rhi::Buffer>& outIndexBuf
) {
    auto vbRes = vpx::rhi::Buffer::Create({
        .context = &ctx,
        .size = vertices.size() * sizeof(glm::vec3),
        .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        .memoryType = vpx::rhi::BufferMemoryType::Upload,
        .debugName = "TestRT_Vertices"
    });
    if (!vbRes.has_value()) { ADD_FAILURE() << "Failed to allocate TestRT_Vertices"; return nullptr; }
    outVertexBuf = std::move(vbRes.value());
    outVertexBuf->Upload(std::span<const glm::vec3>(vertices));

    auto ibRes = vpx::rhi::Buffer::Create({
        .context = &ctx,
        .size = indices.size() * sizeof(uint32_t),
        .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        .memoryType = vpx::rhi::BufferMemoryType::Upload,
        .debugName = "TestRT_Indices"
    });
    if (!ibRes.has_value()) { ADD_FAILURE() << "Failed to allocate TestRT_Indices"; return nullptr; }
    outIndexBuf = std::move(ibRes.value());
    outIndexBuf->Upload(std::span<const uint32_t>(indices));

    std::array<VkAccelerationStructureGeometryKHR, 2> geos{};
    std::array<VkAccelerationStructureBuildRangeInfoKHR, 2> ranges{};
    std::array<uint32_t, 2> maxPrims{};
    uint32_t geoCount = 0;

    auto pushGeo = [&](uint32_t primCount, VkDeviceSize idxByteOffset, VkGeometryFlagsKHR flags) {
        geos[geoCount] = VkAccelerationStructureGeometryKHR{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
            .geometry = {
                .triangles = {
                    .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                    .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
                    .vertexData = { .deviceAddress = outVertexBuf->GetDeviceAddress() },
                    .vertexStride = sizeof(glm::vec3),
                    .maxVertex = static_cast<uint32_t>(vertices.size() - 1u),
                    .indexType = VK_INDEX_TYPE_UINT32,
                    .indexData = { .deviceAddress = outIndexBuf->GetDeviceAddress() + idxByteOffset }
                }
            },
            .flags = flags
        };
        ranges[geoCount] = VkAccelerationStructureBuildRangeInfoKHR{
            .primitiveCount = primCount
        };
        maxPrims[geoCount] = primCount;
        ++geoCount;
    };

    if (opaqueTriCount > 0) {
        pushGeo(opaqueTriCount, 0u, VK_GEOMETRY_OPAQUE_BIT_KHR);
    }
    if (maskTriCount > 0) {
        pushGeo(maskTriCount, static_cast<VkDeviceSize>(opaqueTriCount) * 12u, 0u);
    }

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                 (allowCompaction
                      ? static_cast<VkBuildAccelerationStructureFlagsKHR>(VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR)
                      : VkBuildAccelerationStructureFlagsKHR{0}),
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .geometryCount = geoCount,
        .pGeometries = geos.data()
    };
    VkAccelerationStructureBuildSizesInfoKHR sizes{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR
    };
    vkGetAccelerationStructureBuildSizesKHR(
        ctx.GetDevice(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &buildInfo, maxPrims.data(), &sizes
    );

    auto blasRes = vpx::rhi::AccelerationStructure::Create({
        .context = &ctx,
        .size = sizes.accelerationStructureSize,
        .debugName = "TestRT_BLAS",
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR
    });
    if (!blasRes.has_value()) { ADD_FAILURE() << "Failed to create TestRT_BLAS"; return nullptr; }
    auto blas = std::move(blasRes.value());
    auto scratchRes = vpx::rhi::Buffer::Create({
        .context = &ctx,
        .size = static_cast<size_t>(sizes.buildScratchSize),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = vpx::rhi::BufferMemoryType::DeviceLocal,
        .debugName = "TestRT_BlasScratch",
        .minAlignment = ctx.GetGpuInfo().rayTracing.minScratchOffsetAlignment
    });
    if (!scratchRes.has_value()) { ADD_FAILURE() << "Failed to allocate TestRT_BlasScratch"; return nullptr; }
    auto scratch = std::move(scratchRes.value());

    buildInfo.dstAccelerationStructure = blas->GetHandle();
    buildInfo.scratchData.deviceAddress = scratch->GetDeviceAddress();

    const VkAccelerationStructureBuildRangeInfoKHR* pRanges = ranges.data();
    const bool ok = GpuTestHarness::SubmitAndWait([&](VkCommandBuffer cmd) {
        vpx::rhi::CmdBufferBarrier(
            cmd, outVertexBuf->GetHandle(),
            VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT
        );
        vpx::rhi::CmdBufferBarrier(
            cmd, outIndexBuf->GetHandle(),
            VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT
        );
        vkCmdBuildAccelerationStructuresKHR(cmd, 1u, &buildInfo, &pRanges);
        vpx::rhi::CmdMemoryBarrier(
            cmd,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
        );
    });
    EXPECT_TRUE(ok);
    return blas;
}

[[nodiscard]] std::unique_ptr<vpx::rhi::AccelerationStructure> BuildTestTlas(
    const vpx::rhi::Context& ctx,
    const vpx::rhi::AccelerationStructure& blas
) {
    const VkAccelerationStructureInstanceKHR inst{
        .transform = vpx::rhi::ToVkTransformMatrix(glm::mat4(1.0f)),
        .instanceCustomIndex = 0u,
        .mask = 0xFFu,
        .instanceShaderBindingTableRecordOffset = 0u,
        .flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
        .accelerationStructureReference = blas.GetDeviceAddress()
    };
    auto instBufRes = vpx::rhi::Buffer::Create({
        .context = &ctx,
        .size = sizeof(VkAccelerationStructureInstanceKHR),
        .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        .memoryType = vpx::rhi::BufferMemoryType::Upload,
        .debugName = "TestRT_Instance",
        .minAlignment = 16u
    });
    if (!instBufRes.has_value()) { ADD_FAILURE() << "Failed to allocate TestRT_Instance"; return nullptr; }
    auto instBuf = std::move(instBufRes.value());
    instBuf->UploadValue(inst);

    const VkAccelerationStructureGeometryKHR tlasGeo{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        .geometry = {
            .instances = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                .arrayOfPointers = VK_FALSE,
                .data = { .deviceAddress = instBuf->GetDeviceAddress() }
            }
        }
    };
    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .geometryCount = 1u,
        .pGeometries = &tlasGeo
    };
    const uint32_t instCount = 1u;
    VkAccelerationStructureBuildSizesInfoKHR sizes{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR
    };
    vkGetAccelerationStructureBuildSizesKHR(
        ctx.GetDevice(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &buildInfo, &instCount, &sizes
    );

    auto tlasRes = vpx::rhi::AccelerationStructure::Create({
        .context = &ctx,
        .size = sizes.accelerationStructureSize,
        .debugName = "TestRT_TLAS",
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
    });
    if (!tlasRes.has_value()) { ADD_FAILURE() << "Failed to create TestRT_TLAS"; return nullptr; }
    auto tlas = std::move(tlasRes.value());
    auto scratchRes = vpx::rhi::Buffer::Create({
        .context = &ctx,
        .size = static_cast<size_t>(sizes.buildScratchSize),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = vpx::rhi::BufferMemoryType::DeviceLocal,
        .debugName = "TestRT_TlasScratch",
        .minAlignment = ctx.GetGpuInfo().rayTracing.minScratchOffsetAlignment
    });
    if (!scratchRes.has_value()) { ADD_FAILURE() << "Failed to allocate TestRT_TlasScratch"; return nullptr; }
    auto scratch = std::move(scratchRes.value());

    buildInfo.dstAccelerationStructure = tlas->GetHandle();
    buildInfo.scratchData.deviceAddress = scratch->GetDeviceAddress();
    const VkAccelerationStructureBuildRangeInfoKHR range{ .primitiveCount = 1u };
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;

    const bool ok = GpuTestHarness::SubmitAndWait([&](VkCommandBuffer cmd) {
        vpx::rhi::CmdBufferBarrier(
            cmd, instBuf->GetHandle(),
            VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT
        );
        vkCmdBuildAccelerationStructuresKHR(cmd, 1u, &buildInfo, &pRange);
        vpx::rhi::CmdMemoryBarrier(
            cmd,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
        );
    });
    EXPECT_TRUE(ok);
    return tlas;
}

[[nodiscard]] std::vector<RayTestOutput> TraceRays(
    const vpx::rhi::Context& ctx,
    const RtPipelineBundle& pipe,
    const vpx::rhi::AccelerationStructure& tlas,
    const std::vector<RayTestInput>& inputs,
    uint32_t mode
) {
    auto inBufRes = vpx::rhi::Buffer::Create({
        .context = &ctx,
        .size = inputs.size() * sizeof(RayTestInput),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = vpx::rhi::BufferMemoryType::Upload,
        .debugName = "TestRT_Inputs"
    });
    if (!inBufRes.has_value()) { ADD_FAILURE() << "Failed to allocate TestRT_Inputs"; return {}; }
    auto inBuf = std::move(inBufRes.value());
    inBuf->Upload(std::span<const RayTestInput>(inputs));

    auto outBufRes = vpx::rhi::Buffer::Create({
        .context = &ctx,
        .size = inputs.size() * sizeof(RayTestOutput),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = vpx::rhi::BufferMemoryType::Readback,
        .debugName = "TestRT_Outputs"
    });
    if (!outBufRes.has_value()) { ADD_FAILURE() << "Failed to allocate TestRT_Outputs"; return {}; }
    auto outBuf = std::move(outBufRes.value());

    const VkAccelerationStructureKHR tlasHandle = tlas.GetHandle();
    const VkWriteDescriptorSetAccelerationStructureKHR asWrite{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
        .accelerationStructureCount = 1u,
        .pAccelerationStructures = &tlasHandle
    };
    const VkWriteDescriptorSet writeSet{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = &asWrite,
        .dstBinding = 0u,
        .descriptorCount = 1u,
        .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR
    };
    const RayTestPushConstants pc{
        .inputsAddr = inBuf->GetDeviceAddress(),
        .outputsAddr = outBuf->GetDeviceAddress(),
        .rayCount = static_cast<uint32_t>(inputs.size()),
        .mode = mode
    };
    const uint32_t groups = (static_cast<uint32_t>(inputs.size()) + 63u) / 64u;

    const bool ok = GpuTestHarness::SubmitAndWait([&](VkCommandBuffer cmd) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipelineLayout, 0u, 1u, &writeSet);
        vkCmdPushConstants(cmd, pipe.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, groups, 1u, 1u);
        vpx::rhi::CmdBufferBarrier(
            cmd, outBuf->GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT
        );
    });
    EXPECT_TRUE(ok);

    outBuf->Invalidate(outBuf->GetSize());
    std::vector<RayTestOutput> outputs(inputs.size());
    std::memcpy(outputs.data(), outBuf->GetMappedData(), outputs.size() * sizeof(RayTestOutput));
    return outputs;
}

TEST_F(GpuTest, RayTracing_AnalyticHitDistance) {
    const auto& ctx = *vpx::test::GpuTestEnvironment::GetContext();
    if (!ctx.GetGpuInfo().rayTracing.rayQuerySupported) {
        GTEST_SKIP() << "Ray query not supported on this device";
    }

    RtPipelineBundle pipe = CreateTestRayQueryPipeline(ctx);
    ASSERT_NE(pipe.pipeline, VK_NULL_HANDLE);

    const std::vector<glm::vec3> verts = {
        { -2.0f, -2.0f, -5.0f }, {  2.0f, -2.0f, -5.0f },
        {  2.0f,  2.0f, -5.0f }, { -2.0f,  2.0f, -5.0f }
    };
    const std::vector<uint32_t> indices = { 0, 1, 2, 0, 2, 3 };
    std::unique_ptr<vpx::rhi::Buffer> vb, ib;
    auto blas = BuildTestBlas(ctx, verts, indices, 2u, 0u, false, vb, ib);
    auto tlas = BuildTestTlas(ctx, *blas);

    const std::vector<RayTestInput> rays = {
        { .originAndTMin = { 0.0f, 0.0f, 0.0f, 0.0f }, .dirAndTMax = { 0.0f, 0.0f, -1.0f, 100.0f } }
    };
    const auto out = TraceRays(ctx, pipe, *tlas, rays, 0u);
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].status, 1u);
    EXPECT_NEAR(out[0].hitT, 5.0f, 1e-4f);

    pipe.Destroy(ctx.GetDevice());
}

TEST_F(GpuTest, RayTracing_ZeroSelfIntersection) {
    const auto& ctx = *vpx::test::GpuTestEnvironment::GetContext();
    if (!ctx.GetGpuInfo().rayTracing.rayQuerySupported) {
        GTEST_SKIP() << "Ray query not supported on this device";
    }

    RtPipelineBundle pipe = CreateTestRayQueryPipeline(ctx);
    ASSERT_NE(pipe.pipeline, VK_NULL_HANDLE);

    const float heights[] = { 0.0f, 0.01f, 100.0f, 5000.0f };
    for (float y : heights) {
        const std::vector<glm::vec3> verts = {
            { -50.0f, y, -50.0f }, {  50.0f, y, -50.0f },
            {  50.0f, y,  50.0f }, { -50.0f, y,  50.0f }
        };
        const std::vector<uint32_t> indices = { 0, 1, 2, 0, 2, 3 };
        std::unique_ptr<vpx::rhi::Buffer> vb, ib;
        auto blas = BuildTestBlas(ctx, verts, indices, 2u, 0u, false, vb, ib);
        auto tlas = BuildTestTlas(ctx, *blas);

        std::vector<RayTestInput> rays;
        rays.reserve(256);
        for (uint32_t i = 0; i < 256u; ++i) {
            const float u = (static_cast<float>(i) + 0.5f) / 256.0f;
            const float phi = 2.0f * std::numbers::pi_v<float> * u * 17.0f;
            const float cosTheta = std::max(0.02f, u);
            const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
            rays.push_back(RayTestInput{
                .originAndTMin = { 0.0f, y, 0.0f, 0.0f },
                .dirAndTMax = { sinTheta * std::cos(phi), cosTheta, sinTheta * std::sin(phi), 1000.0f }
            });
        }

        const auto out = TraceRays(ctx, pipe, *tlas, rays, 1u);
        for (size_t i = 0; i < out.size(); ++i) {
            EXPECT_EQ(out[i].status, 0u) << "Self-intersection at y=" << y << ", ray=" << i;
        }
    }

    pipe.Destroy(ctx.GetDevice());
}

TEST_F(GpuTest, RayTracing_AlphaMaskCutout) {
    const auto& ctx = *vpx::test::GpuTestEnvironment::GetContext();
    if (!ctx.GetGpuInfo().rayTracing.rayQuerySupported) {
        GTEST_SKIP() << "Ray query not supported on this device";
    }

    RtPipelineBundle pipe = CreateTestRayQueryPipeline(ctx);
    ASSERT_NE(pipe.pipeline, VK_NULL_HANDLE);

    // Geo 0: OPAQUE wall at z = -10. Geo 1: MASK checkerboard quad at z = -5.
    const std::vector<glm::vec3> verts = {
        { -4.0f, -4.0f, -10.0f }, {  4.0f, -4.0f, -10.0f },
        {  4.0f,  4.0f, -10.0f }, { -4.0f,  4.0f, -10.0f },
        { -2.0f, -2.0f,  -5.0f }, {  2.0f, -2.0f,  -5.0f },
        {  2.0f,  2.0f,  -5.0f }, { -2.0f,  2.0f,  -5.0f }
    };
    const std::vector<uint32_t> indices = {
        0, 1, 2, 0, 2, 3,
        4, 5, 6, 4, 6, 7
    };
    std::unique_ptr<vpx::rhi::Buffer> vb, ib;
    auto blas = BuildTestBlas(ctx, verts, indices, 2u, 2u, false, vb, ib);
    auto tlas = BuildTestTlas(ctx, *blas);

    // Cell (0.5, 0.5) -> floor(2.5)+floor(2.5)=4 (even, opaque -> t=5)
    // Cell (-0.5, 0.5) -> floor(1.5)+floor(2.5)=3 (odd, transparent -> t=10)
    const std::vector<RayTestInput> rays = {
        { .originAndTMin = {  0.5f, 0.5f, 0.0f, 0.0f }, .dirAndTMax = { 0.0f, 0.0f, -1.0f, 50.0f } },
        { .originAndTMin = { -0.5f, 0.5f, 0.0f, 0.0f }, .dirAndTMax = { 0.0f, 0.0f, -1.0f, 50.0f } }
    };
    const auto out = TraceRays(ctx, pipe, *tlas, rays, 2u);
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[0].status, 1u);
    EXPECT_EQ(out[0].geometryIndex, 1u);
    EXPECT_NEAR(out[0].hitT, 5.0f, 1e-4f);
    EXPECT_EQ(out[1].status, 1u);
    EXPECT_EQ(out[1].geometryIndex, 0u);
    EXPECT_NEAR(out[1].hitT, 10.0f, 1e-4f);

    pipe.Destroy(ctx.GetDevice());
}

TEST_F(GpuTest, RayTracing_BlasCompactionEquivalence) {
    const auto& ctx = *vpx::test::GpuTestEnvironment::GetContext();
    if (!ctx.GetGpuInfo().rayTracing.rayQuerySupported) {
        GTEST_SKIP() << "Ray query not supported on this device";
    }

    RtPipelineBundle pipe = CreateTestRayQueryPipeline(ctx);
    ASSERT_NE(pipe.pipeline, VK_NULL_HANDLE);

    // Build a procedural UV sphere (enough triangles for meaningful compaction).
    constexpr uint32_t k_Rings = 24;
    constexpr uint32_t k_Sectors = 32;
    std::vector<glm::vec3> verts;
    std::vector<uint32_t> indices;
    for (uint32_t r = 0; r <= k_Rings; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(k_Rings);
        const float phi = v * std::numbers::pi_v<float>;
        for (uint32_t s = 0; s <= k_Sectors; ++s) {
            const float u = static_cast<float>(s) / static_cast<float>(k_Sectors);
            const float theta = u * 2.0f * std::numbers::pi_v<float>;
            verts.emplace_back(
                std::sin(phi) * std::cos(theta),
                std::cos(phi),
                std::sin(phi) * std::sin(theta)
            );
        }
    }
    for (uint32_t r = 0; r < k_Rings; ++r) {
        for (uint32_t s = 0; s < k_Sectors; ++s) {
            const uint32_t a = r * (k_Sectors + 1u) + s;
            const uint32_t b = a + (k_Sectors + 1u);
            indices.insert(indices.end(), { a, b, a + 1u, a + 1u, b, b + 1u });
        }
    }

    std::unique_ptr<vpx::rhi::Buffer> vb, ib;
    const uint32_t triCount = static_cast<uint32_t>(indices.size() / 3u);
    auto blas = BuildTestBlas(ctx, verts, indices, triCount, 0u, true, vb, ib);

    // Query compacted size via VkQueryPool.
    VkQueryPool queryPool = VK_NULL_HANDLE;
    const VkQueryPoolCreateInfo qpInfo{
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
        .queryCount = 1u
    };
    ASSERT_EQ(vkCreateQueryPool(ctx.GetDevice(), &qpInfo, nullptr, &queryPool), VK_SUCCESS);

    const VkAccelerationStructureKHR blasHandle = blas->GetHandle();
    ASSERT_TRUE(GpuTestHarness::SubmitAndWait([&](VkCommandBuffer cmd) {
        vkCmdResetQueryPool(cmd, queryPool, 0u, 1u);
        vkCmdWriteAccelerationStructuresPropertiesKHR(
            cmd, 1u, &blasHandle,
            VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
            queryPool, 0u
        );
    }));

    VkDeviceSize compactedSize = 0;
    ASSERT_EQ(vkGetQueryPoolResults(
        ctx.GetDevice(), queryPool, 0u, 1u, sizeof(compactedSize), &compactedSize,
        sizeof(compactedSize), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT
    ), VK_SUCCESS);
    vkDestroyQueryPool(ctx.GetDevice(), queryPool, nullptr);

    ASSERT_GT(compactedSize, 0u);
    ASSERT_LE(compactedSize, blas->GetSize());

    auto compactedRes = vpx::rhi::AccelerationStructure::Create({
        .context = &ctx,
        .size = compactedSize,
        .debugName = "TestRT_BLAS_Compacted",
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR
    });
    ASSERT_TRUE(compactedRes.has_value());
    auto compactedBlas = std::move(compactedRes.value());

    const VkCopyAccelerationStructureInfoKHR copyInfo{
        .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
        .src = blas->GetHandle(),
        .dst = compactedBlas->GetHandle(),
        .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR
    };
    ASSERT_TRUE(GpuTestHarness::SubmitAndWait([&](VkCommandBuffer cmd) {
        vkCmdCopyAccelerationStructureKHR(cmd, &copyInfo);
    }));

    auto tlasOrig = BuildTestTlas(ctx, *blas);
    auto tlasComp = BuildTestTlas(ctx, *compactedBlas);

    std::vector<RayTestInput> rays;
    rays.reserve(256);
    for (uint32_t i = 0; i < 256u; ++i) {
        const float x = -1.2f + 2.4f * (static_cast<float>(i % 16u) / 15.0f);
        const float y = -1.2f + 2.4f * (static_cast<float>(i / 16u) / 15.0f);
        rays.push_back(RayTestInput{
            .originAndTMin = { x, y, 5.0f, 0.0f },
            .dirAndTMax = { 0.0f, 0.0f, -1.0f, 20.0f }
        });
    }

    const auto outOrig = TraceRays(ctx, pipe, *tlasOrig, rays, 0u);
    const auto outComp = TraceRays(ctx, pipe, *tlasComp, rays, 0u);
    ASSERT_EQ(outOrig.size(), outComp.size());
    for (size_t i = 0; i < outOrig.size(); ++i) {
        EXPECT_EQ(outOrig[i].status, outComp[i].status);
        EXPECT_FLOAT_EQ(outOrig[i].hitT, outComp[i].hitT);
    }

    pipe.Destroy(ctx.GetDevice());
}

} // namespace
