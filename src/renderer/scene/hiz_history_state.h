#pragma once

#include "renderer/scene/frame_uniforms.h"

#include <glm/glm.hpp>

#include <cstdint>

namespace vpx::renderer {

class Camera;
class HiZPyramid;
class MeshletCuller;
class MeshletModel;

struct FrameHiZDecision {
    bool runCulling = true;
    bool useHiZ = false;
    bool runTwoPhase = false;
    bool buildEndOfFrameHiZ = false;
    uint32_t hizFlags = 0u;
};

struct FrameUniformsBuildInfo {
    const Camera* camera = nullptr;
    const MeshletModel* model = nullptr;
    const MeshletCuller* culler = nullptr;
    const HiZPyramid* hizPyramid = nullptr;
    uint32_t frameIndex = 0u;
    uint32_t rtFrameCounter = 0u;
    uint32_t rtFlags = 0u;
    float sunIntensity = 3.0f;
    float sunAngularRadiusRad = 0.0f;
    uint32_t dfgLutTexIdx = 0u;
    uint32_t envCubemapIdx = 0u;
    uint64_t hdriSatRectsAddr = 0u;
    uint64_t hdriSplitTreeAddr = 0u;
    uint64_t hashGridAccumAddr = 0u;
    uint64_t hashGridResolvedAddr = 0u;
    float hashGridMinCellSize = 0.05f;
    uint32_t debugMode = 0u;
    uint32_t toneMapMode = 0u;
    float exposureEV = 0.0f;
    float totalTime = 0.0f;
};

// Tracks previous-frame Hi-Z reprojection history, freeze-view state, and builds GpuFrameUniforms.
class HiZHistoryState final {
public:
    [[nodiscard]] FrameHiZDecision EvaluateFrame(bool freezeView, bool hizAvailable) const noexcept;

    [[nodiscard]] GpuFrameUniforms BuildFrameUniforms(
        const FrameUniformsBuildInfo& info,
        const FrameHiZDecision& decision
    ) const noexcept;

    void CommitFrame(
        const FrameHiZDecision& decision,
        const Camera& camera
    ) noexcept;

    void InvalidateHistory() noexcept { m_historyValid = false; }

    void ResetForNewScene() noexcept {
        m_historyValid = false;
        m_hasPrevCamera = false;
        m_hasValidCullData = false;
        m_frozenHadPhase2 = false;
    }

    [[nodiscard]] bool IsHistoryValid() const noexcept { return m_historyValid; }
    [[nodiscard]] bool HasValidCullData() const noexcept { return m_hasValidCullData; }

    [[nodiscard]] bool IsHiZEnabled() const noexcept { return m_enableHiZ; }
    void SetHiZEnabled(bool enabled) noexcept {
        if (!m_enableHiZ && enabled) {
            InvalidateHistory();
        }
        m_enableHiZ = enabled;
    }

    [[nodiscard]] bool IsTwoPhaseEnabled() const noexcept { return m_enableTwoPhase; }
    void SetTwoPhaseEnabled(bool enabled) noexcept { m_enableTwoPhase = enabled; }

private:
    glm::mat4 m_prevView{ 1.0f };
    glm::mat4 m_prevViewProj{ 1.0f };
    glm::vec4 m_prevProjParams{ 0.0f };
    bool m_historyValid = false;
    bool m_hasPrevCamera = false;
    bool m_enableHiZ = true;
    bool m_enableTwoPhase = true;
    bool m_hasValidCullData = false;
    bool m_frozenHadPhase2 = false;
};

} // namespace vpx::renderer
