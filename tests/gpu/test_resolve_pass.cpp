#include "gpu_test_env.h"
#include "gpu_test_harness.h"

#include "core/geometry.h"
#include "renderer/passes/dfg_lut_generator.h"
#include "renderer/passes/resolve_pass.h"
#include "renderer/passes/visibility_pass.h"
#include "renderer/scene/frame_uniforms.h"
#include "renderer/scene/gpu_material.h"
#include "renderer/scene/meshlet.h"
#include "renderer/scene/meshlet_culler.h"
#include "renderer/targets/hdr_color_buffer.h"
#include "renderer/targets/visibility_buffer.h"
#include "rhi/pipeline/bindless_heap.h"
#include "rhi/resources/buffer.h"
#include "rhi/resources/image.h"

#include <gtest/gtest.h>
#include <glm/glm.hpp>
#include <glm/packing.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

using vpx::test::GpuTest;
using vpx::test::GpuTestHarness;

[[nodiscard]] std::unique_ptr<vpx::rhi::Buffer> UploadBda(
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

TEST_F(GpuTest, SyntheticVisBufferResolvesFiniteHdrAndWhiteFurnace) {
    constexpr uint32_t k_Size = 64u;
    auto heapRes = vpx::rhi::BindlessHeap::Create(*m_ctx);
    ASSERT_TRUE(heapRes.has_value());
    auto& heap = *heapRes.value();

    const std::filesystem::path shaderDir(VPX_SHADER_DIR);
    auto dfgRes = vpx::renderer::GenerateDfgLut(*m_ctx, heap, shaderDir / "dfg_lut.comp.spv", 128u);
    ASSERT_TRUE(dfgRes.has_value());

    // CCW triangle in Vulkan Y-down NDC centered at Reverse-Z depth 0.5f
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

    vpx::renderer::GpuMaterial mat{};
    mat.baseColorFactor = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);
    mat.metallicFactor = 1.0f;
    mat.roughnessFactor = 0.5f;
    mat.occlusionStrength = 1.0f;

    vpx::renderer::GpuCullingParams cullParams{};
    vpx::renderer::GpuCullingOutputs cullOut{};
    const VkDrawMeshTasksIndirectCommandEXT drawCmd{ .groupCountX = 1u, .groupCountY = 1u, .groupCountZ = 1u };
    const uint32_t drawCount = 1u;

    auto posBuf = UploadBda(*m_ctx, pos.data(), sizeof(pos), 0u, "ResTest_Pos");
    auto attrBuf = UploadBda(*m_ctx, attrs.data(), sizeof(attrs), 0u, "ResTest_Attr");
    auto mBuf = UploadBda(*m_ctx, &meshlet, sizeof(meshlet), 0u, "ResTest_Meshlet");
    auto mvBuf = UploadBda(*m_ctx, mVerts.data(), sizeof(mVerts), 0u, "ResTest_MVerts");
    auto mtBuf = UploadBda(*m_ctx, mTris.data(), sizeof(mTris), 0u, "ResTest_MTris");
    auto mbBuf = UploadBda(*m_ctx, &bounds, sizeof(bounds), 0u, "ResTest_Bounds");
    auto matBuf = UploadBda(*m_ctx, &mat, sizeof(mat), 0u, "ResTest_Mat");
    auto cpBuf = UploadBda(*m_ctx, &cullParams, sizeof(cullParams), 0u, "ResTest_CullParams");
    auto coBuf = UploadBda(*m_ctx, &cullOut, sizeof(cullOut), 0u, "ResTest_CullOut");
    auto indBuf = UploadBda(*m_ctx, &drawCmd, sizeof(drawCmd), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, "ResTest_Ind");
    auto cntBuf = UploadBda(*m_ctx, &drawCount, sizeof(drawCount), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, "ResTest_Cnt");
    ASSERT_TRUE(posBuf && attrBuf && mBuf && mvBuf && mtBuf && mbBuf && matBuf && cpBuf && coBuf && indBuf && cntBuf);

    vpx::renderer::GpuFrameUniforms frame{};
    frame.viewProj = glm::mat4(1.0f);
    frame.invViewProj = glm::mat4(1.0f);
    frame.modelMatrix = glm::mat4(1.0f);
    frame.cameraPosAndExposure = glm::vec4(0.0f, 0.0f, 2.0f, 0.0f);
    frame.sunDirAndIntensity = glm::vec4(0.0f, 0.0f, 1.0f, 3.0f);
    frame.sunColorAndSkyFallback = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);
    frame.vertexPositionsAddr = posBuf->GetDeviceAddress();
    frame.vertexAttributesAddr = attrBuf->GetDeviceAddress();
    frame.meshletsAddr = mBuf->GetDeviceAddress();
    frame.meshletVerticesAddr = mvBuf->GetDeviceAddress();
    frame.meshletTrianglesAddr = mtBuf->GetDeviceAddress();
    frame.meshletBoundsAddr = mbBuf->GetDeviceAddress();
    frame.materialsAddr = matBuf->GetDeviceAddress();
    frame.cullingParamsAddr = cpBuf->GetDeviceAddress();
    frame.cullingOutputAddr = coBuf->GetDeviceAddress();
    frame.dfgLutTexIdx = dfgRes->handle.GetIndex();
    frame.totalMeshlets = 1u;
    frame.opaqueMeshletCount = 1u;

    auto frameBuf = UploadBda(*m_ctx, &frame, sizeof(frame), 0u, "ResTest_Frame");
    ASSERT_NE(frameBuf, nullptr);

    auto visBufRes = vpx::renderer::VisibilityBuffer::Create(*m_ctx, { .width = k_Size, .height = k_Size, .debugName = "ResTest_VisBuf" });
    ASSERT_TRUE(visBufRes.has_value());
    auto& visBuf = *visBufRes.value();

    auto hdrRes = vpx::renderer::HdrColorBuffer::Create(*m_ctx, { .width = k_Size, .height = k_Size, .debugName = "ResTest_Hdr" });
    ASSERT_TRUE(hdrRes.has_value());
    auto& hdrBuf = *hdrRes.value();

    auto depthRes = vpx::rhi::Image::Create(vpx::rhi::ImageCreateInfo{
        .context = m_ctx,
        .width = k_Size,
        .height = k_Size,
        .format = VK_FORMAT_D32_SFLOAT,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        .aspectFlags = VK_IMAGE_ASPECT_DEPTH_BIT,
        .debugName = "ResTest_Depth"
    });
    ASSERT_TRUE(depthRes.has_value());

    auto visPassRes = vpx::renderer::VisibilityPass::Create(*m_ctx, vpx::renderer::VisibilityPassCreateInfo{
        .taskShaderPath = shaderDir / "meshlet.task.spv",
        .meshShaderPath = shaderDir / "meshlet.mesh.spv",
        .fragmentShaderPath = shaderDir / "meshlet.frag.spv",
        .maskMeshShaderPath = shaderDir / "meshlet_mask.mesh.spv",
        .maskFragmentShaderPath = shaderDir / "meshlet_mask.frag.spv",
        .bindlessSetLayout = heap.GetLayout(),
        .debugName = "ResTest_VisPass"
    });
    ASSERT_TRUE(visPassRes.has_value());

    auto resolvePassRes = vpx::renderer::ResolvePass::Create(*m_ctx, vpx::renderer::ResolvePassCreateInfo{
        .shaderPath = shaderDir / "visbuffer_resolve.comp.spv",
        .bindlessSetLayout = heap.GetLayout(),
        .debugName = "ResTest_ResolvePass"
    });
    ASSERT_TRUE(resolvePassRes.has_value());

    auto runResolveMode = [&](uint32_t mode) -> std::vector<glm::vec4> {
        frame.debugMode = mode;
        frameBuf->Upload(&frame, sizeof(frame));
        const bool ok = GpuTestHarness::SubmitAndWait([&](VkCommandBuffer cmd) {
            if (visBuf.GetCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED) {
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
                    .image = depthRes.value()->GetHandle(),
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
                visPassRes.value()->Execute(cmd, vpx::renderer::VisibilityPassParams{
                    .visibilityBuffer = visBuf,
                    .depthImage = depthRes.value()->GetHandle(),
                    .depthImageView = depthRes.value()->GetView(),
                    .screenExtent = VkExtent2D{ k_Size, k_Size },
                    .bindlessDescriptorSet = heap.GetDescriptorSet(),
                    .pushConstants = {
                        .frameUniformsAddr = frameBuf->GetDeviceAddress(),
                        .meshletOffset = 0u,
                        .meshletCount = 1u,
                        .cullingFlags = 0u
                    },
                    .opaqueMeshletCount = 1u,
                    .maskMeshletCount = 0u,
                    .indirectBuffer = indBuf->GetHandle(),
                    .countBuffer = cntBuf->GetHandle()
                });
            }
            resolvePassRes.value()->Execute(cmd, vpx::renderer::ResolvePassParams{
                .visibilityBuffer = visBuf,
                .hdrColorBuffer = hdrBuf,
                .bindlessDescriptorSet = heap.GetDescriptorSet(),
                .frameUniformsAddress = frameBuf->GetDeviceAddress(),
                .screenExtent = VkExtent2D{ k_Size, k_Size }
            });
        });
        EXPECT_TRUE(ok);

        const std::vector<uint8_t> bytes = GpuTestHarness::ReadbackImage(
            hdrBuf.GetImage(),
            hdrBuf.GetCurrentLayout(),
            VK_IMAGE_ASPECT_COLOR_BIT,
            VkExtent2D{ k_Size, k_Size },
            /*bytesPerTexel=*/8u
        );
        const size_t expectedBytes = static_cast<size_t>(k_Size) * k_Size * 8u;
        if (bytes.size() != expectedBytes) {
            ADD_FAILURE() << "HDR readback size mismatch: " << bytes.size() << " vs " << expectedBytes;
            return {};
        }
        std::vector<glm::vec4> pixels(static_cast<size_t>(k_Size) * k_Size);
        for (size_t i = 0; i < pixels.size(); ++i) {
            uint32_t rg = 0u;
            uint32_t ba = 0u;
            std::memcpy(&rg, bytes.data() + i * 8u, 4u);
            std::memcpy(&ba, bytes.data() + i * 8u + 4u, 4u);
            const glm::vec2 rgF = glm::unpackHalf2x16(rg);
            const glm::vec2 baF = glm::unpackHalf2x16(ba);
            pixels[i] = glm::vec4(rgF.x, rgF.y, baF.x, baF.y);
        }
        return pixels;
    };

    // Mode 0: PBR resolve produces finite non-negative HDR and distinct foreground vs sky
    const auto pbrPixels = runResolveMode(0u);
    ASSERT_EQ(pbrPixels.size(), static_cast<size_t>(k_Size) * k_Size);
    for (size_t i = 0; i < pbrPixels.size(); ++i) {
        const glm::vec4& p = pbrPixels[i];
        ASSERT_TRUE(std::isfinite(p.r) && std::isfinite(p.g) && std::isfinite(p.b) && std::isfinite(p.a));
        EXPECT_GE(p.r, 0.0f);
        EXPECT_GE(p.g, 0.0f);
        EXPECT_GE(p.b, 0.0f);
    }
    const glm::vec4 centerPbr = pbrPixels[32u * k_Size + 32u];
    const glm::vec4 skyPbr = pbrPixels[0u];
    EXPECT_GT(glm::length(glm::vec3(centerPbr - skyPbr)), 1e-3f);

    // Mode 8: White Furnace (roughness=0.5, metallic=1.0, white albedo) preserves unit energy
    const auto furnacePixels = runResolveMode(8u);
    ASSERT_EQ(furnacePixels.size(), static_cast<size_t>(k_Size) * k_Size);
    const glm::vec4 centerFurnace = furnacePixels[32u * k_Size + 32u];
    EXPECT_NEAR(centerFurnace.r, 1.0f, 0.05f);
    EXPECT_NEAR(centerFurnace.g, 1.0f, 0.05f);
    EXPECT_NEAR(centerFurnace.b, 1.0f, 0.05f);

    const uint64_t retireValue = vpx::test::GpuTestEnvironment::NextTimelineValue();
    heap.ScheduleDestroy(dfgRes->handle, std::move(dfgRes->image), retireValue);
    heap.CollectGarbage(retireValue);
}

} // namespace
