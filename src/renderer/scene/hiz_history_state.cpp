#include "renderer/scene/hiz_history_state.h"

#include "core/assert.h"
#include "renderer/scene/camera.h"
#include "renderer/scene/meshlet_culler.h"
#include "renderer/scene/meshlet_model.h"
#include "renderer/targets/hiz_pyramid.h"

#include <cmath>

namespace vpx::renderer {

namespace {

[[nodiscard]] glm::vec4 ComputeProjParams(const Camera& camera) noexcept {
    const glm::mat4& proj = camera.GetProjectionMatrix();
    return glm::vec4(
        proj[0][0],
        std::abs(proj[1][1]),
        camera.GetNearPlane(),
        camera.GetFarPlane()
    );
}

} // namespace

FrameHiZDecision HiZHistoryState::EvaluateFrame(bool freezeView, bool hizAvailable) const noexcept {
    FrameHiZDecision d{};
    d.runCulling = !(freezeView && m_hasValidCullData);
    d.useHiZ = m_enableHiZ && hizAvailable;
    d.runTwoPhase = d.runCulling
        ? (d.useHiZ && m_enableTwoPhase && m_historyValid)
        : m_frozenHadPhase2;
    d.buildEndOfFrameHiZ = d.runCulling && d.useHiZ;

    if (d.useHiZ) {
        d.hizFlags |= k_HiZFlagEnableHiZ;
        if (m_enableTwoPhase) {
            d.hizFlags |= k_HiZFlagEnableTwoPhase;
        }
        if (m_historyValid) {
            d.hizFlags |= k_HiZFlagHistoryValid;
        }
    }
    return d;
}

GpuFrameUniforms HiZHistoryState::BuildFrameUniforms(
    const FrameUniformsBuildInfo& info,
    const FrameHiZDecision& decision
) const noexcept {
    VPX_ASSERT(info.camera != nullptr, "HiZHistoryState::BuildFrameUniforms requires non-null camera");
    VPX_ASSERT(info.model != nullptr, "HiZHistoryState::BuildFrameUniforms requires non-null model");
    VPX_ASSERT(info.culler != nullptr, "HiZHistoryState::BuildFrameUniforms requires non-null culler");

    const glm::mat4 modelMatrix = glm::mat4(1.0f);
    const glm::mat4& view = info.camera->GetViewMatrix();
    const glm::mat4 mvp = info.camera->GetViewProjectionMatrix() * modelMatrix;
    const glm::vec4 projParams = ComputeProjParams(*info.camera);
    const bool hizAvailable = (info.hizPyramid != nullptr && info.hizPyramid->GetBindlessHandle().IsValid());
    const glm::uvec4 hizParams = hizAvailable
        ? glm::uvec4(
            info.hizPyramid->GetWidth(),
            info.hizPyramid->GetHeight(),
            info.hizPyramid->GetMipCount(),
            info.hizPyramid->GetBindlessIndex())
        : glm::uvec4(0u);

    return GpuFrameUniforms{
        .viewProj = mvp,
        .invViewProj = glm::inverse(mvp),
        .modelMatrix = modelMatrix,
        .cameraPosAndExposure = glm::vec4(info.camera->GetPosition(), info.exposureEV),
        .sunDirAndIntensity = glm::vec4(glm::normalize(glm::vec3(0.577f, 0.707f, 0.408f)), info.sunIntensity),
        .sunColorAndSkyFallback = glm::vec4(1.0f, 0.96f, 0.90f, 1.0f),
        .vertexPositionsAddr = info.model->GetVertexPositionBufferAddress(),
        .vertexAttributesAddr = info.model->GetVertexAttributeBufferAddress(),
        .meshletsAddr = info.model->GetMeshletBufferAddress(),
        .meshletVerticesAddr = info.model->GetMeshletVerticesAddress(),
        .meshletTrianglesAddr = info.model->GetMeshletTrianglesAddress(),
        .meshletBoundsAddr = info.model->GetMeshletBoundsAddress(),
        .materialsAddr = info.model->GetMaterialBufferAddress(),
        .cullingParamsAddr = info.culler->GetCullingParamsAddress(info.frameIndex),
        .cullingOutputAddr = info.culler->GetCullingOutputAddress(info.frameIndex),
        .dfgLutTexIdx = info.dfgLutTexIdx,
        .prefilteredEnvCubemapIdx = info.envCubemapIdx,
        .debugMode = info.debugMode,
        .toneMapMode = info.toneMapMode,
        .totalMeshlets = info.model->GetTotalMeshlets(),
        .opaqueMeshletCount = info.model->GetOpaqueMeshletCount(),
        .maskMeshletCount = info.model->GetMaskMeshletCount(),
        .time = info.totalTime,
        .view = view,
        .prevView = m_hasPrevCamera ? m_prevView : view,
        .prevViewProj = m_hasPrevCamera ? m_prevViewProj : mvp,
        .projParams = projParams,
        .prevProjParams = m_hasPrevCamera ? m_prevProjParams : projParams,
        .hizParams = hizParams,
        .visibleOpaqueIdsAddr = info.culler->GetVisibleOpaqueIdsAddress(),
        .visibleMaskIdsAddr = info.culler->GetVisibleMaskIdsAddress(),
        .phase2CandidatesAddr = info.culler->GetPhase2CandidateIdsAddress(),
        .hizFlags = decision.hizFlags,
        .rtIndicesAddr = info.model->GetRtIndexBufferAddress(),
        .rtTriMaterialAddr = info.model->GetRtTriMaterialBufferAddress(),
        .opaqueTriangleCount = info.model->GetOpaqueTriangleCount(),
        .rtFlags = info.rtFlags,
        .sunAngularRadiusRad = info.sunAngularRadiusRad,
        .frameIndex = info.rtFrameCounter,
        .emissiveTrianglesAddr = info.model->GetEmissiveTriangleBufferAddress(),
        .emissiveCdfAddr = info.model->GetEmissiveCdfBufferAddress(),
        .hdriSatRectsAddr = info.hdriSatRectsAddr,
        .hdriSplitTreeAddr = info.hdriSplitTreeAddr,
        .emissiveTriangleCount = info.model->GetEmissiveTriangleCount(),
        .restirReuseTexIdx = { 0u, 0u, 0u },
        .totalEmissiveFlux = info.model->GetTotalEmissiveFlux(),
        .hashGridMinCellSize = info.hashGridMinCellSize,
        .hashGridAccumAddr = info.hashGridAccumAddr,
        .hashGridResolvedAddr = info.hashGridResolvedAddr
    };
}

void HiZHistoryState::CommitFrame(
    const FrameHiZDecision& decision,
    const Camera& camera
) noexcept {
    if (!decision.runCulling) {
        return;
    }
    m_hasValidCullData = true;
    m_frozenHadPhase2 = decision.runTwoPhase;
    m_prevView = camera.GetViewMatrix();
    m_prevViewProj = camera.GetViewProjectionMatrix();
    m_prevProjParams = ComputeProjParams(camera);
    m_hasPrevCamera = true;
    m_historyValid = decision.buildEndOfFrameHiZ;
}

} // namespace vpx::renderer
