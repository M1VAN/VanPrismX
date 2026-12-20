#include "gpu_test_env.h"
#include "gpu_test_harness.h"

#include "core/geometry.h"
#include "renderer/passes/visibility_pass.h"
#include "renderer/scene/frame_uniforms.h"
#include "renderer/scene/gpu_material.h"
#include "renderer/scene/meshlet.h"
#include "renderer/scene/meshlet_culler.h"
#include "renderer/targets/visibility_buffer.h"
#include "rhi/pipeline/bindless_heap.h"
#include "rhi/resources/buffer.h"
#include "rhi/resources/image.h"

#include <gtest/gtest.h>
#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <vector>

namespace {

using vpx::test::GpuTest;
using vpx::test::GpuTestHarness;

struct SyntheticTriangleScene {
    std::unique_ptr<vpx::rhi::Buffer> positions;
    std::unique_ptr<vpx::rhi::Buffer> attributes;
    std::unique_ptr<vpx::rhi::Buffer> meshlets;
    std::unique_ptr<vpx::rhi::Buffer> meshletVertices;
    std::unique_ptr<vpx::rhi::Buffer> meshletTriangles;
    std::unique_ptr<vpx::rhi::Buffer> meshletBounds;
    std::unique_ptr<vpx::rhi::Buffer> materials;
    std::unique_ptr<vpx::rhi::Buffer> cullingParams;
    std::unique_ptr<vpx::rhi::Buffer> cullingOutputs;
    std::unique_ptr<vpx::rhi::Buffer> frameUniforms;
    std::unique_ptr<vpx::rhi::Buffer> indirectBuffer;
    std::unique_ptr<vpx::rhi::Buffer> countBuffer;

    [[nodiscard]] static std::unique_ptr<vpx::rhi::Buffer> MakeUploadBda(
        const vpx::rhi::Context& ctx,
        const void* data,
        size_t size,
        VkBufferUsageFlags extraUsage,
        const char* name
    ) {
        auto res = vpx::rhi::Buffer::Create(vpx::rhi::BufferCreateInfo{
            .context = &ctx,
            .size = size,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | extraUsage,
            .memoryType = vpx::rhi::BufferMemoryType::Upload,
            .debugName = name
        });
        if (!res.has_value()) {
            return nullptr;
        }
        res.value()->Upload(data, size);
        return std::move(res.value());
    }
};

[[nodiscard]] SyntheticTriangleScene CreateSyntheticTriangle(
    const vpx::rhi::Context& ctx,
    const vpx::renderer::GpuMaterial& mat,
    uint32_t dfgLutIdx = 0u,
    uint32_t debugMode = 0u
) {
    SyntheticTriangleScene s{};
    // CCW triangle in Vulkan Y-down NDC centered at Reverse-Z depth 0.5f, leaving corners uncovered
    const std::array<vpx::VertexPosition, 3> pos = {{
        { { -0.5f, -0.5f, 0.5f } },
        { {  0.0f,  0.5f, 0.5f } },
        { {  0.5f, -0.5f, 0.5f } }
    }};
    const uint32_t octN = vpx::EncodeOctNormal({ 0.0f, 0.0f, 1.0f });
    const uint32_t octT = vpx::EncodeOctTangent({ 1.0f, 0.0f, 0.0f }, 1.0f);
    const std::array<vpx::VertexAttribute, 3> attrs = {{
        { { 0.0f, 0.0f }, octN, octT },
        { { 1.0f, 0.0f }, octN, octT },
        { { 0.5f, 1.0f }, octN, octT }
    }};
    const vpx::renderer::Meshlet meshlet{
        .vertexOffset = 0u,
        .triangleOffset = 0u,
        .packedCountsAndMaterial = vpx::renderer::Meshlet::PackCountsAndMaterial(3u, 1u, 0u),
        .flags = 0u
    };
    const std::array<uint32_t, 3> mVerts = { 0u, 1u, 2u };
    const std::array<uint8_t, 4> mTris = { 0u, 1u, 2u, 0u };
    const vpx::renderer::MeshletBounds bounds{
        .center = { 0.0f, 0.0f, 0.5f },
        .radius = 1.0f,
        .coneAxis = { 0.0f, 0.0f, 1.0f },
        .coneCutoff = 1.0f
    };

    vpx::renderer::GpuCullingParams cullParams{};
    vpx::renderer::GpuCullingOutputs cullOut{};
    const VkDrawMeshTasksIndirectCommandEXT cmd{ .groupCountX = 1u, .groupCountY = 1u, .groupCountZ = 1u };
    const uint32_t count = 1u;

    s.positions = SyntheticTriangleScene::MakeUploadBda(ctx, pos.data(), sizeof(pos), 0u, "VisTest_Pos");
    s.attributes = SyntheticTriangleScene::MakeUploadBda(ctx, attrs.data(), sizeof(attrs), 0u, "VisTest_Attr");
    s.meshlets = SyntheticTriangleScene::MakeUploadBda(ctx, &meshlet, sizeof(meshlet), 0u, "VisTest_Meshlet");
    s.meshletVertices = SyntheticTriangleScene::MakeUploadBda(ctx, mVerts.data(), sizeof(mVerts), 0u, "VisTest_MVerts");
    s.meshletTriangles = SyntheticTriangleScene::MakeUploadBda(ctx, mTris.data(), sizeof(mTris), 0u, "VisTest_MTris");
    s.meshletBounds = SyntheticTriangleScene::MakeUploadBda(ctx, &bounds, sizeof(bounds), 0u, "VisTest_Bounds");
    s.materials = SyntheticTriangleScene::MakeUploadBda(ctx, &mat, sizeof(mat), 0u, "VisTest_Mat");
    s.cullingParams = SyntheticTriangleScene::MakeUploadBda(ctx, &cullParams, sizeof(cullParams), 0u, "VisTest_CullParams");
    s.cullingOutputs = SyntheticTriangleScene::MakeUploadBda(ctx, &cullOut, sizeof(cullOut), 0u, "VisTest_CullOut");
    s.indirectBuffer = SyntheticTriangleScene::MakeUploadBda(ctx, &cmd, sizeof(cmd), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, "VisTest_Indirect");
    s.countBuffer = SyntheticTriangleScene::MakeUploadBda(ctx, &count, sizeof(count), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, "VisTest_Count");
    if (!s.positions || !s.attributes || !s.meshlets || !s.meshletVertices ||
        !s.meshletTriangles || !s.meshletBounds || !s.materials || !s.cullingParams ||
        !s.cullingOutputs || !s.indirectBuffer || !s.countBuffer) {
        return {};
    }

    vpx::renderer::GpuFrameUniforms frame{};
    frame.viewProj = glm::mat4(1.0f);
    frame.invViewProj = glm::mat4(1.0f);
    frame.modelMatrix = glm::mat4(1.0f);
    frame.cameraPosAndExposure = glm::vec4(0.0f, 0.0f, 2.0f, 0.0f);
    frame.vertexPositionsAddr = s.positions->GetDeviceAddress();
    frame.vertexAttributesAddr = s.attributes->GetDeviceAddress();
    frame.meshletsAddr = s.meshlets->GetDeviceAddress();
    frame.meshletVerticesAddr = s.meshletVertices->GetDeviceAddress();
    frame.meshletTrianglesAddr = s.meshletTriangles->GetDeviceAddress();
    frame.meshletBoundsAddr = s.meshletBounds->GetDeviceAddress();
    frame.materialsAddr = s.materials->GetDeviceAddress();
    frame.cullingParamsAddr = s.cullingParams->GetDeviceAddress();
    frame.cullingOutputAddr = s.cullingOutputs->GetDeviceAddress();
    frame.dfgLutTexIdx = dfgLutIdx;
    frame.debugMode = debugMode;
    frame.totalMeshlets = 1u;
    frame.opaqueMeshletCount = 1u;

    s.frameUniforms = SyntheticTriangleScene::MakeUploadBda(ctx, &frame, sizeof(frame), 0u, "VisTest_Frame");
    return s;
}

TEST_F(GpuTest, SingleScreenAlignedTriangleWritesBitExactVisBufferIds) {
    constexpr uint32_t k_Size = 64u;
    auto heapRes = vpx::rhi::BindlessHeap::Create(*m_ctx);
    ASSERT_TRUE(heapRes.has_value());
    auto& heap = *heapRes.value();

    vpx::renderer::GpuMaterial mat{};
    mat.baseColorFactor = glm::vec4(1.0f);
    const auto scene = CreateSyntheticTriangle(*m_ctx, mat);
    ASSERT_NE(scene.frameUniforms, nullptr);

    auto visBufRes = vpx::renderer::VisibilityBuffer::Create(*m_ctx, { .width = k_Size, .height = k_Size, .debugName = "VisTest_VisBuf" });
    ASSERT_TRUE(visBufRes.has_value());
    auto& visBuf = *visBufRes.value();

    auto depthRes = vpx::rhi::Image::Create(vpx::rhi::ImageCreateInfo{
        .context = m_ctx,
        .width = k_Size,
        .height = k_Size,
        .format = VK_FORMAT_D32_SFLOAT,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .aspectFlags = VK_IMAGE_ASPECT_DEPTH_BIT,
        .debugName = "VisTest_Depth"
    });
    ASSERT_TRUE(depthRes.has_value());
    auto& depth = *depthRes.value();

    const std::filesystem::path shaderDir(VPX_SHADER_DIR);
    auto passRes = vpx::renderer::VisibilityPass::Create(*m_ctx, vpx::renderer::VisibilityPassCreateInfo{
        .taskShaderPath = shaderDir / "meshlet.task.spv",
        .meshShaderPath = shaderDir / "meshlet.mesh.spv",
        .fragmentShaderPath = shaderDir / "meshlet.frag.spv",
        .maskMeshShaderPath = shaderDir / "meshlet_mask.mesh.spv",
        .maskFragmentShaderPath = shaderDir / "meshlet_mask.frag.spv",
        .bindlessSetLayout = heap.GetLayout(),
        .debugName = "VisTest_Pass"
    });
    ASSERT_TRUE(passRes.has_value());
    auto& pass = *passRes.value();

    ASSERT_TRUE(GpuTestHarness::SubmitAndWait([&](VkCommandBuffer cmd) {
        visBuf.TransitionLayout(cmd, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        const VkImageMemoryBarrier2 depthBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            .srcAccessMask = 0u,
            .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
            .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = depth.GetHandle(),
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                .baseMipLevel = 0u,
                .levelCount = 1u,
                .baseArrayLayer = 0u,
                .layerCount = 1u
            }
        };
        const VkDependencyInfo dep{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1u,
            .pImageMemoryBarriers = &depthBarrier
        };
        vkCmdPipelineBarrier2(cmd, &dep);

        const vpx::renderer::VisibilityPassParams params{
            .visibilityBuffer = visBuf,
            .depthImage = depth.GetHandle(),
            .depthImageView = depth.GetView(),
            .screenExtent = VkExtent2D{ k_Size, k_Size },
            .bindlessDescriptorSet = heap.GetDescriptorSet(),
            .pushConstants = vpx::renderer::MeshletPushConstants{
                .frameUniformsAddr = scene.frameUniforms->GetDeviceAddress(),
                .meshletOffset = 0u,
                .meshletCount = 1u,
                .cullingFlags = 0u
            },
            .opaqueMeshletCount = 1u,
            .maskMeshletCount = 0u,
            .indirectBuffer = scene.indirectBuffer->GetHandle(),
            .opaqueIndirectOffset = 0u,
            .maskIndirectOffset = 0u,
            .countBuffer = scene.countBuffer->GetHandle(),
            .opaqueCountOffset = 0u,
            .maskCountOffset = 0u
        };
        pass.Execute(cmd, params);
    }));

    const std::vector<uint8_t> visBytes = GpuTestHarness::ReadbackImage(
        visBuf.GetImage(),
        visBuf.GetCurrentLayout(),
        VK_IMAGE_ASPECT_COLOR_BIT,
        VkExtent2D{ k_Size, k_Size },
        /*bytesPerTexel=*/8u
    );
    ASSERT_EQ(visBytes.size(), static_cast<size_t>(k_Size) * k_Size * 8u);

    auto readVis = [&](uint32_t x, uint32_t y) -> glm::uvec2 {
        glm::uvec2 v{};
        std::memcpy(&v, visBytes.data() + (static_cast<size_t>(y) * k_Size + x) * 8u, 8u);
        return v;
    };

    EXPECT_EQ(readVis(32u, 32u), glm::uvec2(0u, 0u));
    EXPECT_EQ(readVis(0u, 0u), glm::uvec2(0xFFFFFFFFu, 0xFFFFFFFFu));
    EXPECT_EQ(readVis(63u, 63u), glm::uvec2(0xFFFFFFFFu, 0xFFFFFFFFu));

    const std::vector<uint8_t> depthBytes = GpuTestHarness::ReadbackImage(
        depth.GetHandle(),
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        VK_IMAGE_ASPECT_DEPTH_BIT,
        VkExtent2D{ k_Size, k_Size },
        /*bytesPerTexel=*/4u
    );
    ASSERT_EQ(depthBytes.size(), static_cast<size_t>(k_Size) * k_Size * 4u);

    auto readDepth = [&](uint32_t x, uint32_t y) -> float {
        float d = 0.0f;
        std::memcpy(&d, depthBytes.data() + (static_cast<size_t>(y) * k_Size + x) * 4u, 4u);
        return d;
    };

    EXPECT_NEAR(readDepth(32u, 32u), 0.5f, 1e-4f);
    EXPECT_FLOAT_EQ(readDepth(0u, 0u), 0.0f);
    EXPECT_FLOAT_EQ(readDepth(63u, 63u), 0.0f);
}

} // namespace
