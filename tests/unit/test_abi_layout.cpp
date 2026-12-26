#include "core/geometry.h"
#include "renderer/passes/hiz_pass.h"
#include "renderer/passes/resolve_pass.h"
#include "renderer/passes/visibility_pass.h"
#include "renderer/scene/frame_uniforms.h"
#include "renderer/scene/gpu_material.h"
#include "renderer/scene/meshlet.h"
#include "renderer/scene/meshlet_culler.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <type_traits>

namespace {

// Compile-time ABI parity against src/shaders/common/gpu_types.slang,
// src/shaders/meshlet.task.slang, and src/shaders/visbuffer_resolve.comp.slang
// under -fvk-use-scalar-layout.
static_assert(std::is_trivially_copyable_v<vpx::VertexPosition>);
static_assert(sizeof(vpx::VertexPosition) == 12u);

static_assert(std::is_trivially_copyable_v<vpx::VertexAttribute>);
static_assert(sizeof(vpx::VertexAttribute) == 16u);
static_assert(alignof(vpx::VertexAttribute) == 16u);
static_assert(offsetof(vpx::VertexAttribute, uv) == 0u);
static_assert(offsetof(vpx::VertexAttribute, octNormal) == 8u);
static_assert(offsetof(vpx::VertexAttribute, octTangentAndSign) == 12u);

static_assert(std::is_trivially_copyable_v<vpx::renderer::Meshlet>);
static_assert(sizeof(vpx::renderer::Meshlet) == 16u);
static_assert(alignof(vpx::renderer::Meshlet) == 16u);
static_assert(offsetof(vpx::renderer::Meshlet, vertexOffset) == 0u);
static_assert(offsetof(vpx::renderer::Meshlet, triangleOffset) == 4u);
static_assert(offsetof(vpx::renderer::Meshlet, packedCountsAndMaterial) == 8u);
static_assert(offsetof(vpx::renderer::Meshlet, flags) == 12u);

static_assert(std::is_trivially_copyable_v<vpx::renderer::MeshletBounds>);
static_assert(sizeof(vpx::renderer::MeshletBounds) == 32u);
static_assert(alignof(vpx::renderer::MeshletBounds) == 16u);
static_assert(offsetof(vpx::renderer::MeshletBounds, center) == 0u);
static_assert(offsetof(vpx::renderer::MeshletBounds, radius) == 12u);
static_assert(offsetof(vpx::renderer::MeshletBounds, coneAxis) == 16u);
static_assert(offsetof(vpx::renderer::MeshletBounds, coneCutoff) == 28u);

static_assert(std::is_trivially_copyable_v<vpx::renderer::GpuMaterial>);
static_assert(sizeof(vpx::renderer::GpuMaterial) == 96u);
static_assert(alignof(vpx::renderer::GpuMaterial) == 16u);
static_assert(offsetof(vpx::renderer::GpuMaterial, baseColorFactor) == 0u);
static_assert(offsetof(vpx::renderer::GpuMaterial, emissiveFactor) == 16u);
static_assert(offsetof(vpx::renderer::GpuMaterial, metallicFactor) == 28u);
static_assert(offsetof(vpx::renderer::GpuMaterial, roughnessFactor) == 32u);
static_assert(offsetof(vpx::renderer::GpuMaterial, normalScale) == 36u);
static_assert(offsetof(vpx::renderer::GpuMaterial, occlusionStrength) == 40u);
static_assert(offsetof(vpx::renderer::GpuMaterial, alphaCutoff) == 44u);
static_assert(offsetof(vpx::renderer::GpuMaterial, baseColorTexIdx) == 48u);
static_assert(offsetof(vpx::renderer::GpuMaterial, normalTexIdx) == 52u);
static_assert(offsetof(vpx::renderer::GpuMaterial, ormTexIdx) == 56u);
static_assert(offsetof(vpx::renderer::GpuMaterial, emissiveTexIdx) == 60u);
static_assert(offsetof(vpx::renderer::GpuMaterial, uvOffset) == 64u);
static_assert(offsetof(vpx::renderer::GpuMaterial, uvScale) == 72u);
static_assert(offsetof(vpx::renderer::GpuMaterial, uvRotation) == 80u);
static_assert(offsetof(vpx::renderer::GpuMaterial, samplerIdx) == 84u);
static_assert(offsetof(vpx::renderer::GpuMaterial, ior) == 88u);
static_assert(offsetof(vpx::renderer::GpuMaterial, flags) == 92u);

static_assert(std::is_trivially_copyable_v<vpx::renderer::GpuFrameUniforms>);
static_assert(sizeof(vpx::renderer::GpuFrameUniforms) == 464u);
static_assert(alignof(vpx::renderer::GpuFrameUniforms) == 16u);
static_assert(offsetof(vpx::renderer::GpuFrameUniforms, viewProj) == 0u);
static_assert(offsetof(vpx::renderer::GpuFrameUniforms, invViewProj) == 64u);
static_assert(offsetof(vpx::renderer::GpuFrameUniforms, modelMatrix) == 128u);
static_assert(offsetof(vpx::renderer::GpuFrameUniforms, cameraPosAndExposure) == 192u);
static_assert(offsetof(vpx::renderer::GpuFrameUniforms, sunDirAndIntensity) == 208u);
static_assert(offsetof(vpx::renderer::GpuFrameUniforms, sunColorAndSkyFallback) == 224u);
static_assert(offsetof(vpx::renderer::GpuFrameUniforms, shIrradiance) == 240u);
static_assert(offsetof(vpx::renderer::GpuFrameUniforms, vertexPositionsAddr) == 352u);
static_assert(offsetof(vpx::renderer::GpuFrameUniforms, materialsAddr) == 400u);
static_assert(offsetof(vpx::renderer::GpuFrameUniforms, cullingOutputAddr) == 416u);
static_assert(offsetof(vpx::renderer::GpuFrameUniforms, dfgLutTexIdx) == 424u);
static_assert(offsetof(vpx::renderer::GpuFrameUniforms, time) == 452u);

static_assert(std::is_trivially_copyable_v<vpx::renderer::GpuCullingParams>);
static_assert(sizeof(vpx::renderer::GpuCullingParams) == 128u);
static_assert(alignof(vpx::renderer::GpuCullingParams) == 16u);
static_assert(offsetof(vpx::renderer::GpuCullingParams, frustumPlanes) == 0u);
static_assert(offsetof(vpx::renderer::GpuCullingParams, cameraPos) == 96u);

static_assert(std::is_trivially_copyable_v<vpx::renderer::GpuCullingOutputs>);
static_assert(sizeof(vpx::renderer::GpuCullingOutputs) == 4u);

static_assert(std::is_trivially_copyable_v<vpx::renderer::MeshletPushConstants>);
static_assert(sizeof(vpx::renderer::MeshletPushConstants) == 24u);
static_assert(offsetof(vpx::renderer::MeshletPushConstants, frameUniformsAddr) == 0u);
static_assert(offsetof(vpx::renderer::MeshletPushConstants, meshletOffset) == 8u);
static_assert(offsetof(vpx::renderer::MeshletPushConstants, meshletCount) == 12u);
static_assert(offsetof(vpx::renderer::MeshletPushConstants, cullingFlags) == 16u);
static_assert(offsetof(vpx::renderer::MeshletPushConstants, _pad) == 20u);

static_assert(std::is_trivially_copyable_v<vpx::renderer::ResolvePushConstants>);
static_assert(sizeof(vpx::renderer::ResolvePushConstants) == 32u);
static_assert(offsetof(vpx::renderer::ResolvePushConstants, frameUniformsAddr) == 0u);
static_assert(offsetof(vpx::renderer::ResolvePushConstants, screenExtent) == 8u);
static_assert(offsetof(vpx::renderer::ResolvePushConstants, hizTexIdx) == 16u);
static_assert(offsetof(vpx::renderer::ResolvePushConstants, hizMipPreview) == 20u);
static_assert(offsetof(vpx::renderer::ResolvePushConstants, hizExtent) == 24u);

static_assert(std::is_trivially_copyable_v<vpx::renderer::HiZPassPushConstants>);
static_assert(sizeof(vpx::renderer::HiZPassPushConstants) == 16u);
static_assert(offsetof(vpx::renderer::HiZPassPushConstants, srcExtent) == 0u);
static_assert(offsetof(vpx::renderer::HiZPassPushConstants, dstExtent) == 8u);

TEST(AbiLayoutTest, GpuStructsMatchScalarLayout) {
    EXPECT_EQ(sizeof(vpx::renderer::GpuFrameUniforms), 464u);
    EXPECT_EQ(sizeof(vpx::renderer::GpuMaterial), 96u);
    EXPECT_EQ(sizeof(vpx::renderer::Meshlet), 16u);
    EXPECT_EQ(sizeof(vpx::renderer::MeshletBounds), 32u);
    EXPECT_GE(vpx::renderer::k_FrameUniformsSlotStride, sizeof(vpx::renderer::GpuFrameUniforms));
}

} // namespace
