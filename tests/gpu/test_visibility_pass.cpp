#include "gpu_test_env.h"
#include "gpu_test_harness.h"

#include "core/geometry.h"
#include "renderer/passes/hiz_pass.h"
#include "renderer/passes/visibility_pass.h"
#include "renderer/scene/camera.h"
#include "renderer/scene/frame_uniforms.h"
#include "renderer/scene/gpu_material.h"
#include "renderer/scene/meshlet.h"
#include "renderer/scene/meshlet_culler.h"
#include "renderer/targets/hiz_pyramid.h"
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
    std::unique_ptr<vpx::rhi::Buffer> cullCounters;
    std::unique_ptr<vpx::rhi::Buffer> visibleOpaqueIds;
    std::unique_ptr<vpx::rhi::Buffer> frameUniforms;
    std::unique_ptr<vpx::rhi::Buffer> indirectBuffer;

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
        res.value()->Upload(std::span<const std::byte>(static_cast<const std::byte*>(data), size));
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
    const vpx::renderer::GpuCullCounters counters{ .phase1VisibleOpaque = 1u };
    const uint32_t visibleId0 = 0u;
    const VkDrawMeshTasksIndirectCommandEXT cmd{ .groupCountX = 1u, .groupCountY = 1u, .groupCountZ = 1u };

    s.positions = SyntheticTriangleScene::MakeUploadBda(ctx, pos.data(), sizeof(pos), 0u, "VisTest_Pos");
    s.attributes = SyntheticTriangleScene::MakeUploadBda(ctx, attrs.data(), sizeof(attrs), 0u, "VisTest_Attr");
    s.meshlets = SyntheticTriangleScene::MakeUploadBda(ctx, &meshlet, sizeof(meshlet), 0u, "VisTest_Meshlet");
    s.meshletVertices = SyntheticTriangleScene::MakeUploadBda(ctx, mVerts.data(), sizeof(mVerts), 0u, "VisTest_MVerts");
    s.meshletTriangles = SyntheticTriangleScene::MakeUploadBda(ctx, mTris.data(), sizeof(mTris), 0u, "VisTest_MTris");
    s.meshletBounds = SyntheticTriangleScene::MakeUploadBda(ctx, &bounds, sizeof(bounds), 0u, "VisTest_Bounds");
    s.materials = SyntheticTriangleScene::MakeUploadBda(ctx, &mat, sizeof(mat), 0u, "VisTest_Mat");
    s.cullingParams = SyntheticTriangleScene::MakeUploadBda(ctx, &cullParams, sizeof(cullParams), 0u, "VisTest_CullParams");
    s.cullingOutputs = SyntheticTriangleScene::MakeUploadBda(ctx, &cullOut, sizeof(cullOut), 0u, "VisTest_CullOut");
    s.cullCounters = SyntheticTriangleScene::MakeUploadBda(ctx, &counters, sizeof(counters), 0u, "VisTest_CullCounters");
    s.visibleOpaqueIds = SyntheticTriangleScene::MakeUploadBda(ctx, &visibleId0, sizeof(visibleId0), 0u, "VisTest_VisibleIds");
    s.indirectBuffer = SyntheticTriangleScene::MakeUploadBda(ctx, &cmd, sizeof(cmd), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, "VisTest_Indirect");
    if (!s.positions || !s.attributes || !s.meshlets || !s.meshletVertices ||
        !s.meshletTriangles || !s.meshletBounds || !s.materials || !s.cullingParams ||
        !s.cullingOutputs || !s.cullCounters || !s.visibleOpaqueIds || !s.indirectBuffer) {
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
    frame.visibleOpaqueIdsAddr = s.visibleOpaqueIds->GetDeviceAddress();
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
        const vpx::renderer::VisibilityPassParams params{
            .visibilityBuffer = visBuf,
            .depthImage = depth.GetHandle(),
            .depthImageView = depth.GetView(),
            .screenExtent = VkExtent2D{ k_Size, k_Size },
            .bindlessDescriptorSet = heap.GetDescriptorSet(),
            .pushConstants = vpx::renderer::MeshletPushConstants{
                .frameUniformsAddr = scene.frameUniforms->GetDeviceAddress(),
                .cullCountersAddr = scene.cullCounters->GetDeviceAddress(),
                .counterSlot = 0u,
                .isMaskPass = 0u,
                .isPhase2 = 0u
            },
            .opaqueMeshletCount = 1u,
            .maskMeshletCount = 0u,
            .indirectBuffer = scene.indirectBuffer->GetHandle(),
            .opaqueIndirectOffset = 0u,
            .maskIndirectOffset = 0u
        };
        pass.Execute(cmd, params);
    }));

    const std::vector<uint8_t> visBytes = GpuTestHarness::ReadbackImage(
        visBuf.GetImage(),
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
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

TEST_F(GpuTest, TwoPhaseZeroFalseCulling) {
    // 3-meshlet disocclusion pan test:
    // - Meshlet 0 (front occluder at z = -2.0, x in [-1.5, 0.5], y in [-1.5, 1.5])
    // - Meshlet 1 (disoccluded target at z = -5.0, x in [-0.3, 0.3], y in [-0.3, 0.3])
    // - Meshlet 2 (permanently occluded target at z = -5.0, x in [-1.25, -0.95], y in [-0.15, 0.15])
    // Frame 0: camera at (0,0,0) -> Meshlets 1 & 2 are occluded behind Meshlet 0.
    // Frame 1: camera pans right to (1.2,0,0) -> Meshlet 1 is disoccluded, Meshlet 2 stays behind Meshlet 0!
    //   Phase 1 culls Meshlets 1 & 2 using Frame 0's prevHiZ (phase1Occluded == 2) ->
    //   Phase 2 rescues ONLY Meshlet 1 (phase2Rescued == 1) and keeps Meshlet 2 culled, with 0 differing pixels.
    constexpr uint32_t k_Size = 128u;
    const std::filesystem::path shaderDir(VPX_SHADER_DIR);

    auto heapRes = vpx::rhi::BindlessHeap::Create(*m_ctx);
    ASSERT_TRUE(heapRes.has_value());
    auto& heap = *heapRes.value();

    // 12 vertices (4 per meshlet), RH CCW quads facing +Z (front-facing for Vulkan Y-down)
    const std::array<vpx::VertexPosition, 12> positions = {{
        // Meshlet 0: front occluder quad at z = -2.0
        { { -1.5f, -1.5f, -2.0f } },
        { {  0.5f, -1.5f, -2.0f } },
        { {  0.5f,  1.5f, -2.0f } },
        { { -1.5f,  1.5f, -2.0f } },
        // Meshlet 1: disoccluded target quad at z = -5.0
        { { -0.3f, -0.3f, -5.0f } },
        { {  0.3f, -0.3f, -5.0f } },
        { {  0.3f,  0.3f, -5.0f } },
        { { -0.3f,  0.3f, -5.0f } },
        // Meshlet 2: permanently occluded quad at z = -5.0 (behind Meshlet 0 in both Frame 0 & Frame 1)
        { { -1.25f, -0.15f, -5.0f } },
        { { -0.95f, -0.15f, -5.0f } },
        { { -0.95f,  0.15f, -5.0f } },
        { { -1.25f,  0.15f, -5.0f } }
    }};
    const uint32_t octN = vpx::EncodeOctNormal({ 0.0f, 0.0f, 1.0f });
    const uint32_t octT = vpx::EncodeOctTangent({ 1.0f, 0.0f, 0.0f }, 1.0f);
    std::array<vpx::VertexAttribute, 12> attrs{};
    for (auto& a : attrs) {
        a = vpx::VertexAttribute{ { 0.0f, 0.0f }, octN, octT };
    }

    const std::array<vpx::renderer::Meshlet, 3> meshlets = {{
        {
            .vertexOffset = 0u,
            .triangleOffset = 0u,
            .packedCountsAndMaterial = vpx::renderer::Meshlet::PackCountsAndMaterial(4u, 2u, 0u),
            .flags = 0u
        },
        {
            .vertexOffset = 4u,
            .triangleOffset = 8u, // 4-byte aligned after 6 bytes + 2 padding bytes
            .packedCountsAndMaterial = vpx::renderer::Meshlet::PackCountsAndMaterial(4u, 2u, 0u),
            .flags = 0u
        },
        {
            .vertexOffset = 8u,
            .triangleOffset = 16u,
            .packedCountsAndMaterial = vpx::renderer::Meshlet::PackCountsAndMaterial(4u, 2u, 0u),
            .flags = 0u
        }
    }};
    const std::array<uint32_t, 12> mVerts = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u };
    // 2 triangles per meshlet (6 bytes + 2 pad bytes each)
    const std::array<uint8_t, 24> mTris = {
        0u, 1u, 2u, 0u, 2u, 3u, 0u, 0u,
        0u, 1u, 2u, 0u, 2u, 3u, 0u, 0u,
        0u, 1u, 2u, 0u, 2u, 3u, 0u, 0u
    };
    const std::array<vpx::renderer::MeshletBounds, 3> bounds = {{
        { .center = { -0.5f, 0.0f, -2.0f }, .radius = 1.803f, .coneAxis = { 0.0f, 0.0f, 1.0f }, .coneCutoff = 1.0f },
        { .center = {  0.0f, 0.0f, -5.0f }, .radius = 0.425f, .coneAxis = { 0.0f, 0.0f, 1.0f }, .coneCutoff = 1.0f },
        { .center = { -1.1f, 0.0f, -5.0f }, .radius = 0.220f, .coneAxis = { 0.0f, 0.0f, 1.0f }, .coneCutoff = 1.0f }
    }};
    const vpx::renderer::GpuMaterial mat{};

    auto posBuf = SyntheticTriangleScene::MakeUploadBda(*m_ctx, positions.data(), sizeof(positions), 0u, "ZFC_Pos");
    auto attrBuf = SyntheticTriangleScene::MakeUploadBda(*m_ctx, attrs.data(), sizeof(attrs), 0u, "ZFC_Attr");
    auto mBuf = SyntheticTriangleScene::MakeUploadBda(*m_ctx, meshlets.data(), sizeof(meshlets), 0u, "ZFC_Meshlets");
    auto mvBuf = SyntheticTriangleScene::MakeUploadBda(*m_ctx, mVerts.data(), sizeof(mVerts), 0u, "ZFC_MVerts");
    auto mtBuf = SyntheticTriangleScene::MakeUploadBda(*m_ctx, mTris.data(), sizeof(mTris), 0u, "ZFC_MTris");
    auto mbBuf = SyntheticTriangleScene::MakeUploadBda(*m_ctx, bounds.data(), sizeof(bounds), 0u, "ZFC_Bounds");
    auto matBuf = SyntheticTriangleScene::MakeUploadBda(*m_ctx, &mat, sizeof(mat), 0u, "ZFC_Mat");
    ASSERT_TRUE(posBuf && attrBuf && mBuf && mvBuf && mtBuf && mbBuf && matBuf);

    auto frameBufRes = vpx::rhi::Buffer::Create(vpx::rhi::BufferCreateInfo{
        .context = m_ctx,
        .size = sizeof(vpx::renderer::GpuFrameUniforms),
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .memoryType = vpx::rhi::BufferMemoryType::Upload,
        .debugName = "ZFC_FrameUbo"
    });
    ASSERT_TRUE(frameBufRes.has_value());
    auto& frameBuf = *frameBufRes.value();

    auto visBufRes = vpx::renderer::VisibilityBuffer::Create(*m_ctx, { .width = k_Size, .height = k_Size, .debugName = "ZFC_VisBuf" });
    ASSERT_TRUE(visBufRes.has_value());
    auto& visBuf = *visBufRes.value();

    auto depthRes = vpx::rhi::Image::Create(vpx::rhi::ImageCreateInfo{
        .context = m_ctx,
        .width = k_Size,
        .height = k_Size,
        .format = VK_FORMAT_D32_SFLOAT,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .aspectFlags = VK_IMAGE_ASPECT_DEPTH_BIT,
        .debugName = "ZFC_Depth"
    });
    ASSERT_TRUE(depthRes.has_value());
    auto& depth = *depthRes.value();

    auto hizRes = vpx::renderer::HiZPyramid::Create(*m_ctx, heap, { .screenWidth = k_Size, .screenHeight = k_Size, .debugName = "ZFC_HiZ" });
    ASSERT_TRUE(hizRes.has_value());
    auto& hiz = *hizRes.value();

    auto visPassRes = vpx::renderer::VisibilityPass::Create(*m_ctx, {
        .meshShaderPath = shaderDir / "meshlet.mesh.spv",
        .fragmentShaderPath = shaderDir / "meshlet.frag.spv",
        .maskMeshShaderPath = shaderDir / "meshlet_mask.mesh.spv",
        .maskFragmentShaderPath = shaderDir / "meshlet_mask.frag.spv",
        .bindlessSetLayout = heap.GetLayout(),
        .debugName = "ZFC_VisPass"
    });
    ASSERT_TRUE(visPassRes.has_value());
    auto& visPass = *visPassRes.value();

    auto hizPassRes = vpx::renderer::HiZPass::Create(*m_ctx, {
        .mip0ShaderPath = shaderDir / "hiz_mip0.comp.spv",
        .downsampleShaderPath = shaderDir / "hiz_downsample.comp.spv",
        .debugName = "ZFC_HiZPass"
    });
    ASSERT_TRUE(hizPassRes.has_value());
    auto& hizPass = *hizPassRes.value();

    auto cullerRes = vpx::renderer::MeshletCuller::Create(*m_ctx, {
        .cullShaderPath = shaderDir / "meshlet_cull.comp.spv",
        .finalizeShaderPath = shaderDir / "meshlet_cull_finalize.comp.spv",
        .bindlessSetLayout = heap.GetLayout(),
        .initialCapacity = 64u,
        .debugName = "ZFC_Culler"
    });
    ASSERT_TRUE(cullerRes.has_value());
    auto& culler = *cullerRes.value();

    const vpx::renderer::Camera cam0(vpx::renderer::CameraCreateInfo{
        .mode = vpx::renderer::CameraMode::Fly,
        .position = { 0.0f, 0.0f, 0.0f },
        .target = { 0.0f, 0.0f, -1.0f },
        .fovDegrees = 60.0f,
        .nearPlane = 0.1f,
        .farPlane = 100.0f,
        .aspect = 1.0f
    });
    const vpx::renderer::Camera cam1(vpx::renderer::CameraCreateInfo{
        .mode = vpx::renderer::CameraMode::Fly,
        .position = { 1.2f, 0.0f, 0.0f },
        .target = { 1.2f, 0.0f, -1.0f },
        .fovDegrees = 60.0f,
        .nearPlane = 0.1f,
        .farPlane = 100.0f,
        .aspect = 1.0f
    });

    struct RunResult {
        std::vector<glm::uvec2> frame1Vis;
        vpx::renderer::GpuCullingOutputs frame1Telemetry{};
    };

    auto runTwoFrames = [&](bool enableHiZ, bool enableTwoPhase) -> RunResult {
        RunResult out{};
        const std::array<const vpx::renderer::Camera*, 2> cams = { &cam0, &cam1 };
        glm::mat4 prevView = cam0.GetViewMatrix();
        glm::mat4 prevViewProj = cam0.GetViewProjectionMatrix();
        glm::vec4 prevProjParams(
            cam0.GetProjectionMatrix()[0][0],
            std::abs(cam0.GetProjectionMatrix()[1][1]),
            cam0.GetNearPlane(),
            cam0.GetFarPlane()
        );
        bool historyValid = false;

        for (uint32_t f = 0u; f < 2u; ++f) {
            const auto& cam = *cams[f];
            const glm::mat4& view = cam.GetViewMatrix();
            const glm::mat4& proj = cam.GetProjectionMatrix();
            const glm::mat4& vp = cam.GetViewProjectionMatrix();
            const glm::vec4 projParams(proj[0][0], std::abs(proj[1][1]), cam.GetNearPlane(), cam.GetFarPlane());
            const uint32_t cullingFlags = culler.UpdateCullingParams(0u, cam);

            uint32_t hizFlags = 0u;
            if (enableHiZ) {
                hizFlags |= vpx::renderer::k_HiZFlagEnableHiZ;
                if (enableTwoPhase) hizFlags |= vpx::renderer::k_HiZFlagEnableTwoPhase;
                if (historyValid)   hizFlags |= vpx::renderer::k_HiZFlagHistoryValid;
            }

            const vpx::renderer::GpuFrameUniforms frame{
                .viewProj = vp,
                .invViewProj = glm::inverse(vp),
                .modelMatrix = glm::mat4(1.0f),
                .cameraPosAndExposure = glm::vec4(cam.GetPosition(), 0.0f),
                .vertexPositionsAddr = posBuf->GetDeviceAddress(),
                .vertexAttributesAddr = attrBuf->GetDeviceAddress(),
                .meshletsAddr = mBuf->GetDeviceAddress(),
                .meshletVerticesAddr = mvBuf->GetDeviceAddress(),
                .meshletTrianglesAddr = mtBuf->GetDeviceAddress(),
                .meshletBoundsAddr = mbBuf->GetDeviceAddress(),
                .materialsAddr = matBuf->GetDeviceAddress(),
                .cullingParamsAddr = culler.GetCullingParamsAddress(0u),
                .cullingOutputAddr = culler.GetCullingOutputAddress(0u),
                .totalMeshlets = 3u,
                .opaqueMeshletCount = 3u,
                .maskMeshletCount = 0u,
                .view = view,
                .prevView = historyValid ? prevView : view,
                .prevViewProj = historyValid ? prevViewProj : vp,
                .projParams = projParams,
                .prevProjParams = historyValid ? prevProjParams : projParams,
                .hizParams = glm::uvec4(hiz.GetWidth(), hiz.GetHeight(), hiz.GetMipCount(), hiz.GetBindlessIndex()),
                .visibleOpaqueIdsAddr = culler.GetVisibleOpaqueIdsAddress(),
                .visibleMaskIdsAddr = culler.GetVisibleMaskIdsAddress(),
                .phase2CandidatesAddr = culler.GetPhase2CandidateIdsAddress(),
                .hizFlags = hizFlags
            };
            frameBuf.UploadValue(frame);

            const bool runTwoPhase = enableHiZ && enableTwoPhase && historyValid;
            const vpx::renderer::MeshletPushConstants pc{
                .frameUniformsAddr = frameBuf.GetDeviceAddress(),
                .cullCountersAddr = culler.GetCullCountersAddress()
            };

            const bool ok = GpuTestHarness::SubmitAndWait([&](VkCommandBuffer cmd) {
                culler.RecordPhase1Cull(cmd, 0u, heap.GetDescriptorSet(), frameBuf.GetDeviceAddress(), 3u, cullingFlags);
                visPass.Execute(cmd, vpx::renderer::VisibilityPassParams{
                    .visibilityBuffer = visBuf,
                    .depthImage = depth.GetHandle(),
                    .depthImageView = depth.GetView(),
                    .screenExtent = VkExtent2D{ k_Size, k_Size },
                    .bindlessDescriptorSet = heap.GetDescriptorSet(),
                    .pushConstants = pc,
                    .opaqueMeshletCount = 3u,
                    .maskMeshletCount = 0u,
                    .indirectBuffer = culler.GetIndirectCommandBuffer(),
                    .opaqueIndirectOffset = vpx::renderer::MeshletCuller::GetIndirectOffset(0u),
                    .maskIndirectOffset = vpx::renderer::MeshletCuller::GetIndirectOffset(1u),
                    .phase = vpx::renderer::VisibilityPassPhase::Phase1Clear
                });
                if (runTwoPhase) {
                    hizPass.Execute(cmd, vpx::renderer::HiZPassParams{
                        .depthImage = depth.GetHandle(),
                        .depthImageView = depth.GetView(),
                        .depthExtent = VkExtent2D{ k_Size, k_Size },
                        .hizPyramid = hiz,
                        .transitionDepthToReadOnly = true
                    });
                    culler.RecordPhase2Cull(cmd, 0u, heap.GetDescriptorSet(), frameBuf.GetDeviceAddress(), cullingFlags);
                    visPass.Execute(cmd, vpx::renderer::VisibilityPassParams{
                        .visibilityBuffer = visBuf,
                        .depthImage = depth.GetHandle(),
                        .depthImageView = depth.GetView(),
                        .screenExtent = VkExtent2D{ k_Size, k_Size },
                        .bindlessDescriptorSet = heap.GetDescriptorSet(),
                        .pushConstants = pc,
                        .opaqueMeshletCount = 3u,
                        .maskMeshletCount = 0u,
                        .indirectBuffer = culler.GetIndirectCommandBuffer(),
                        .opaqueIndirectOffset = vpx::renderer::MeshletCuller::GetIndirectOffset(2u),
                        .maskIndirectOffset = vpx::renderer::MeshletCuller::GetIndirectOffset(3u),
                        .phase = vpx::renderer::VisibilityPassPhase::Phase2Load,
                        .depthWasReadByCompute = true
                    });
                }
                culler.RecordTelemetryCopy(cmd, 0u);
                if (enableHiZ) {
                    hizPass.Execute(cmd, vpx::renderer::HiZPassParams{
                        .depthImage = depth.GetHandle(),
                        .depthImageView = depth.GetView(),
                        .depthExtent = VkExtent2D{ k_Size, k_Size },
                        .hizPyramid = hiz,
                        .transitionDepthToReadOnly = true
                    });
                }
            });
            EXPECT_TRUE(ok);

            prevView = view;
            prevViewProj = vp;
            prevProjParams = projParams;
            historyValid = enableHiZ;

            if (f == 1u) {
                out.frame1Telemetry = culler.ReadbackTelemetry(0u);
                const std::vector<uint8_t> bytes = GpuTestHarness::ReadbackImage(
                    visBuf.GetImage(),
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VkExtent2D{ k_Size, k_Size },
                    /*bytesPerTexel=*/8u
                );
                out.frame1Vis.resize(static_cast<size_t>(k_Size) * k_Size);
                if (bytes.size() == out.frame1Vis.size() * 8u) {
                    std::memcpy(out.frame1Vis.data(), bytes.data(), bytes.size());
                } else {
                    out.frame1Vis.clear();
                }
            }
        }
        return out;
    };

    const RunResult ref = runTwoFrames(/*enableHiZ=*/false, /*enableTwoPhase=*/false);
    const RunResult hizTwoPhase = runTwoFrames(/*enableHiZ=*/true, /*enableTwoPhase=*/true);

    ASSERT_EQ(ref.frame1Vis.size(), static_cast<size_t>(k_Size) * k_Size);
    ASSERT_EQ(hizTwoPhase.frame1Vis.size(), static_cast<size_t>(k_Size) * k_Size);

    // 1. Telemetry proves:
    //    - Both Meshlets 1 & 2 were occluded in Phase 1 by Frame 0's prevHiZ (phase1Occluded == 2)
    //    - Phase 2 rescued ONLY disoccluded Meshlet 1 (phase2Rescued == 1) and kept Meshlet 2 culled!
    EXPECT_EQ(hizTwoPhase.frame1Telemetry.frustumCulled, 0u);
    EXPECT_EQ(hizTwoPhase.frame1Telemetry.coneCulled, 0u);
    EXPECT_EQ(hizTwoPhase.frame1Telemetry.phase1Occluded, 2u);
    EXPECT_EQ(hizTwoPhase.frame1Telemetry.phase1Visible, 1u);
    EXPECT_EQ(hizTwoPhase.frame1Telemetry.phase2Rescued, 1u);
    EXPECT_EQ(hizTwoPhase.frame1Telemetry.visibleMeshlets, 2u);

    // 2. Zero False Culling: every single pixel matches ground truth (after unmasking bit 31 phase tag)
    uint32_t diffPixels = 0u;
    uint32_t wrongPhasePixels = 0u;
    uint32_t meshlet0Pixels = 0u;
    uint32_t meshlet1RescuedPixels = 0u;
    for (size_t i = 0; i < ref.frame1Vis.size(); ++i) {
        const glm::uvec2 r = ref.frame1Vis[i];
        const glm::uvec2 h = hizTwoPhase.frame1Vis[i];
        const glm::uvec2 hUnmasked = (h.x == 0xFFFFFFFFu)
            ? h
            : glm::uvec2(h.x & 0x7FFFFFFFu, h.y);
        if (r != hUnmasked) {
            ++diffPixels;
        }
        if (h.x != 0xFFFFFFFFu) {
            const uint32_t id = h.x & 0x7FFFFFFFu;
            const uint32_t isP2 = (h.x >> 31u) & 1u;
            if (id == 0u) {
                if (isP2 != 0u) ++wrongPhasePixels;
                ++meshlet0Pixels;
            } else if (id == 1u) {
                if (isP2 != 1u) ++wrongPhasePixels;
                ++meshlet1RescuedPixels;
            }
        }
    }
    EXPECT_EQ(diffPixels, 0u);
    EXPECT_EQ(wrongPhasePixels, 0u);
    EXPECT_GT(meshlet0Pixels, 0u);
    EXPECT_GT(meshlet1RescuedPixels, 0u);
}

} // namespace
