#include "gpu_test_env.h"
#include "gpu_test_harness.h"

#include "renderer/passes/shadow_ray_pass.h"
#include "renderer/passes/visibility_pass.h"
#include "renderer/scene/acceleration_structure_manager.h"
#include "renderer/scene/camera.h"
#include "renderer/scene/frame_uniforms.h"
#include "renderer/scene/meshlet.h"
#include "renderer/scene/meshlet_culler.h"
#include "renderer/scene/meshlet_model.h"
#include "renderer/targets/shadow_mask_buffer.h"
#include "renderer/targets/visibility_buffer.h"
#include "rhi/pipeline/bindless_heap.h"
#include "rhi/resources/buffer.h"
#include "rhi/resources/image.h"
#include "rhi/vulkan/barriers.h"
#include "rhi/vulkan/transfer_manager.h"

#include <glm/glm.hpp>
#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <vector>

namespace {

using vpx::test::GpuTest;
using vpx::test::GpuTestHarness;

// CCW upward-facing quad (+Y geometric face normal).
void AppendQuad(
    vpx::renderer::MeshletData& data,
    const glm::vec3& p0,
    const glm::vec3& p1,
    const glm::vec3& p2,
    const glm::vec3& p3,
    const glm::vec3& normal
) {
    const uint32_t vBase = static_cast<uint32_t>(data.positions.size());
    const uint32_t mvBase = static_cast<uint32_t>(data.meshletVertices.size());
    const uint32_t mtBase = static_cast<uint32_t>(data.meshletTriangles.size());
    const uint32_t octN = vpx::EncodeOctNormal(normal);
    const uint32_t octT = vpx::EncodeOctTangent(glm::vec3(1.0f, 0.0f, 0.0f), 1.0f);

    const glm::vec3 pts[4] = { p0, p1, p2, p3 };
    for (int i = 0; i < 4; ++i) {
        data.positions.push_back(vpx::VertexPosition{ .position = { pts[i].x, pts[i].y, pts[i].z } });
        data.attributes.push_back(vpx::VertexAttribute{
            .uv = { (i == 1 || i == 2) ? 1.0f : 0.0f, (i >= 2) ? 1.0f : 0.0f },
            .octNormal = octN,
            .octTangentAndSign = octT
        });
        data.meshletVertices.push_back(vBase + static_cast<uint32_t>(i));
    }

    const uint8_t tris[6] = { 0, 1, 2, 0, 2, 3 };
    data.meshletTriangles.insert(data.meshletTriangles.end(), tris, tris + 6);

    data.meshlets.push_back(vpx::renderer::Meshlet{
        .vertexOffset = mvBase,
        .triangleOffset = mtBase,
        .packedCountsAndMaterial = vpx::renderer::Meshlet::PackCountsAndMaterial(4u, 2u, 0u),
        .flags = 0u
    });
    const glm::vec3 center = (p0 + p1 + p2 + p3) * 0.25f;
    data.bounds.push_back(vpx::renderer::MeshletBounds{
        .center = { center.x, center.y, center.z },
        .radius = glm::length(p2 - p0) * 0.5f,
        .coneAxis = { normal.x, normal.y, normal.z },
        .coneCutoff = 1.0f
    });
}

TEST_F(GpuTest, ShadowPass_GroundAndOccluder) {
    const auto& ctx = *vpx::test::GpuTestEnvironment::GetContext();
    if (!ctx.GetGpuInfo().rayTracing.rayQuerySupported) {
        GTEST_SKIP() << "Ray query not supported on this device";
    }

    constexpr uint32_t k_W = 64u;
    constexpr uint32_t k_H = 64u;
    const std::filesystem::path shaderDir(VPX_SHADER_DIR);

    auto transferRes = vpx::rhi::TransferManager::Create({ .context = &ctx });
    ASSERT_TRUE(transferRes.has_value());
    auto transfer = std::move(transferRes.value());

    auto bindlessRes = vpx::rhi::BindlessHeap::Create(ctx);
    ASSERT_TRUE(bindlessRes.has_value());
    auto bindless = std::move(bindlessRes.value());

    auto visRes = vpx::renderer::VisibilityBuffer::Create(ctx, { .width = k_W, .height = k_H, .debugName = "TestShadow_Vis" });
    ASSERT_TRUE(visRes.has_value());
    auto visBuf = std::move(visRes.value());

    auto depthRes = vpx::rhi::Image::Create(vpx::rhi::ImageCreateInfo{
        .context = &ctx,
        .width = k_W,
        .height = k_H,
        .mipLevels = 1u,
        .format = VK_FORMAT_D32_SFLOAT,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        .aspectFlags = VK_IMAGE_ASPECT_DEPTH_BIT,
        .dedicatedAllocation = true,
        .debugName = "TestShadow_Depth"
    });
    ASSERT_TRUE(depthRes.has_value());
    auto depthImg = std::move(depthRes.value());

    auto maskRes = vpx::renderer::ShadowMaskBuffer::Create(ctx, *bindless, { .width = k_W, .height = k_H, .debugName = "TestShadow_Mask" });
    ASSERT_TRUE(maskRes.has_value());
    auto shadowMask = std::move(maskRes.value());

    // Meshlet 0: CCW ground plane at y = 0 (+Y normal), fully in front of camera at z = 8.
    // Meshlet 1: small CCW occluder quad floating at y = 2 directly above (0, 0, 0).
    vpx::renderer::MeshletData scene;
    AppendQuad(scene, { -4, 0,  4 }, { 4, 0,  4 }, { 4, 0, -4 }, { -4, 0, -4 }, { 0, 1, 0 });
    AppendQuad(scene, { -1, 2,  1 }, { 1, 2,  1 }, { 1, 2, -1 }, { -1, 2, -1 }, { 0, 1, 0 });

    auto modelRes = vpx::renderer::MeshletModel::CreateFromData(ctx, *transfer, scene, "TestShadow_Scene");
    ASSERT_TRUE(modelRes.has_value());
    if (modelRes->receipt.timelineValue > 0) {
        transfer->WaitUntilComplete(modelRes->receipt.timelineValue);
    }
    auto model = std::move(modelRes->model);

    auto asMgrRes = vpx::renderer::AccelerationStructureManager::Create(ctx);
    ASSERT_TRUE(asMgrRes.has_value());
    auto asMgr = std::move(asMgrRes.value());
    asMgr->RequestBlasBuild();

    vpx::renderer::Camera cam;
    cam.SetAspect(1.0f);
    cam.LookAt(glm::vec3(0.0f, 3.0f, 8.0f), glm::vec3(0.0f, 0.0f, 0.0f));

    auto frameBufRes = vpx::rhi::Buffer::Create({
        .context = &ctx,
        .size = sizeof(vpx::renderer::GpuFrameUniforms),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = vpx::rhi::BufferMemoryType::Upload,
        .debugName = "TestShadow_FrameUbo"
    });
    ASSERT_TRUE(frameBufRes.has_value());
    auto frameBuf = std::move(frameBufRes.value());

    auto visIdsRes = vpx::rhi::Buffer::Create({
        .context = &ctx,
        .size = 2u * sizeof(uint32_t),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = vpx::rhi::BufferMemoryType::Upload,
        .debugName = "TestShadow_VisIds"
    });
    ASSERT_TRUE(visIdsRes.has_value());
    auto visIdsBuf = std::move(visIdsRes.value());
    const uint32_t visIds[2] = { 0u, 1u };
    visIdsBuf->Upload(std::span<const uint32_t>(visIds));

    auto countersRes = vpx::rhi::Buffer::Create({
        .context = &ctx,
        .size = sizeof(vpx::renderer::GpuCullCounters),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = vpx::rhi::BufferMemoryType::Upload,
        .debugName = "TestShadow_Counters"
    });
    ASSERT_TRUE(countersRes.has_value());
    auto countersBuf = std::move(countersRes.value());
    const vpx::renderer::GpuCullCounters counters{ .phase1VisibleOpaque = 2u };
    countersBuf->UploadValue(counters);

    auto indirectRes = vpx::rhi::Buffer::Create({
        .context = &ctx,
        .size = sizeof(VkDrawMeshTasksIndirectCommandEXT),
        .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        .memoryType = vpx::rhi::BufferMemoryType::Upload,
        .debugName = "TestShadow_Indirect"
    });
    ASSERT_TRUE(indirectRes.has_value());
    auto indirectBuf = std::move(indirectRes.value());
    const VkDrawMeshTasksIndirectCommandEXT indirectCmd{ .groupCountX = 2u, .groupCountY = 1u, .groupCountZ = 1u };
    indirectBuf->UploadValue(indirectCmd);

    const vpx::renderer::GpuFrameUniforms ubo{
        .viewProj = cam.GetViewProjectionMatrix(),
        .invViewProj = glm::inverse(cam.GetViewProjectionMatrix()),
        .modelMatrix = glm::mat4(1.0f),
        .cameraPosAndExposure = glm::vec4(cam.GetPosition(), 0.0f),
        .sunDirAndIntensity = glm::vec4(0.0f, 1.0f, 0.0f, 1.0f),
        .vertexPositionsAddr = model->GetVertexPositionBufferAddress(),
        .vertexAttributesAddr = model->GetVertexAttributeBufferAddress(),
        .meshletsAddr = model->GetMeshletBufferAddress(),
        .meshletVerticesAddr = model->GetMeshletVerticesAddress(),
        .meshletTrianglesAddr = model->GetMeshletTrianglesAddress(),
        .meshletBoundsAddr = model->GetMeshletBoundsAddress(),
        .materialsAddr = model->GetMaterialBufferAddress(),
        .opaqueMeshletCount = model->GetOpaqueMeshletCount(),
        .maskMeshletCount = model->GetMaskMeshletCount(),
        .visibleOpaqueIdsAddr = visIdsBuf->GetDeviceAddress(),
        .rtIndicesAddr = model->GetRtIndexBufferAddress(),
        .rtTriMaterialAddr = model->GetRtTriMaterialBufferAddress(),
        .opaqueTriangleCount = model->GetOpaqueTriangleCount(),
        .rtFlags = vpx::renderer::k_RtFlagEnableShadows,
        .sunAngularRadiusRad = 0.0f,
        .frameIndex = 0u
    };
    frameBuf->UploadValue(ubo);

    auto visPassRes = vpx::renderer::VisibilityPass::Create(ctx, {
        .meshShaderPath = shaderDir / "meshlet.mesh.spv",
        .fragmentShaderPath = shaderDir / "meshlet.frag.spv",
        .maskMeshShaderPath = shaderDir / "meshlet_mask.mesh.spv",
        .maskFragmentShaderPath = shaderDir / "meshlet_mask.frag.spv",
        .bindlessSetLayout = bindless->GetLayout(),
        .colorFormat = vpx::renderer::VisibilityBuffer::k_Format,
        .depthFormat = VK_FORMAT_D32_SFLOAT,
        .debugName = "TestShadow_VisPass"
    });
    ASSERT_TRUE(visPassRes.has_value());
    auto visPass = std::move(visPassRes.value());

    auto passRes = vpx::renderer::ShadowRayPass::Create(ctx, {
        .shaderPath = shaderDir / "shadow_ray.comp.spv",
        .bindlessSetLayout = bindless->GetLayout(),
        .debugName = "TestShadow_Pass"
    });
    ASSERT_TRUE(passRes.has_value());
    auto shadowPass = std::move(passRes.value());

    const vpx::renderer::MeshletPushConstants visPc{
        .frameUniformsAddr = frameBuf->GetDeviceAddress(),
        .cullCountersAddr = countersBuf->GetDeviceAddress(),
        .counterSlot = 0u,
        .isMaskPass = 0u,
        .isPhase2 = 0u
    };

    ASSERT_TRUE(GpuTestHarness::SubmitAndWait([&](VkCommandBuffer cmd) {
        transfer->RecordAcquireBarriers(cmd, modelRes->receipt.buffersNeedingAcquire);
        asMgr->RecordBuildsAndCompaction(cmd, 0u, 1u, 0u, *model, glm::mat4(1.0f));

        vpx::rhi::CmdBufferBarrier(
            cmd, indirectBuf->GetHandle(),
            VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT,
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
        );
        vpx::rhi::CmdBufferBarrier(
            cmd, countersBuf->GetHandle(),
            VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT,
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
        vpx::rhi::CmdBufferBarrier(
            cmd, visIdsBuf->GetHandle(),
            VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT,
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );

        visPass->Execute(cmd, vpx::renderer::VisibilityPassParams{
            .visibilityBuffer = *visBuf,
            .depthImage = depthImg->GetHandle(),
            .depthImageView = depthImg->GetView(),
            .screenExtent = { k_W, k_H },
            .bindlessDescriptorSet = bindless->GetDescriptorSet(),
            .pushConstants = visPc,
            .opaqueMeshletCount = model->GetOpaqueMeshletCount(),
            .maskMeshletCount = model->GetMaskMeshletCount(),
            .indirectBuffer = indirectBuf->GetHandle(),
            .opaqueIndirectOffset = 0u,
            .maskIndirectOffset = 0u,
            .phase = vpx::renderer::VisibilityPassPhase::Phase1Clear
        });

        shadowPass->Execute(cmd, vpx::renderer::ShadowRayPassParams{
            .visibilityBuffer = *visBuf,
            .shadowMask = *shadowMask,
            .tlas = asMgr->GetTlasHandle(),
            .bindlessDescriptorSet = bindless->GetDescriptorSet(),
            .frameUniformsAddress = frameBuf->GetDeviceAddress(),
            .screenExtent = { k_W, k_H },
            .terminatorStrength = 0.0f
        });
    }));

    const std::vector<uint8_t> bytes = GpuTestHarness::ReadbackImage(
        shadowMask->GetImage(),
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_IMAGE_ASPECT_COLOR_BIT,
        { k_W, k_H },
        1u,
        0u
    );
    ASSERT_EQ(bytes.size(), static_cast<size_t>(k_W) * k_H);

    // Sky pixel (0, 0) must be unoccluded (255).
    EXPECT_EQ(bytes[0], 255u);
    // Ground pixel directly under occluder at (32, 32) must be shadowed (0).
    EXPECT_EQ(bytes[32u * k_W + 32u], 0u);
    // Unoccluded ground pixels to the left/right of the occluder must be lit (255) with zero acne.
    EXPECT_EQ(bytes[32u * k_W + 4u], 255u);
    EXPECT_EQ(bytes[32u * k_W + 60u], 255u);

    shadowPass.reset();
    visPass.reset();
    asMgr.reset();
    model.reset();
    shadowMask.reset();
    depthImg.reset();
    visBuf.reset();
    bindless.reset();
    transfer.reset();
}

} // namespace
