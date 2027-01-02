#pragma once

#include "renderer/scene/camera.h"

#include <volk.h>

#include <cstdint>
#include <string_view>

namespace vpx::renderer {

// Lightweight non-owning UI draw callback so vpx_renderer has zero dependency on vpx_ui.
struct UiRecordCallback {
    using RecordFn = void(*)(VkCommandBuffer cmd, void* userData) noexcept;

    RecordFn record = nullptr;
    void* userData = nullptr;

    [[nodiscard]] bool IsValid() const noexcept { return record != nullptr; }
};

// Plain-data mutable renderer/camera/culling settings exchanged between app/ui and Renderer.
struct RendererSettings {
    float cameraMoveSpeed = 4.0f;
    float cameraSensitivity = 0.15f;
    uint32_t debugMode = 0;     // 0..8 PBR/Geometry, 9: Hi-Z Mip, 10: Hi-Z Phase, 11: RT Shadow Mask, 15: RT MASK Heatmap
    uint32_t toneMapMode = 0;   // 0: Khronos PBR Neutral, 1: AgX, 2: ACES
    float exposureEV = 0.0f;
    int32_t hizMipPreview = -1;
    float sunIntensity = 3.0f;          // 0.0 = procedural sun off (pure HDRI/emissive), default 3.0
    float sunDiskAngleDeg = 0.0f;       // 0.0 = hard shadows, ~0.265 = real sun, up to 3.0
    float terminatorFixStrength = 0.5f; // [0.0, 1.0]

    CameraMode cameraMode = CameraMode::Orbit;
    bool requestCameraReset = false;
    bool enableFrustum = true;
    bool enableCone = true;
    bool enableHiZ = true;
    bool enableTwoPhase = true;
    bool freezeCullingView = false;
    bool enableRtShadows = true;
    bool enableTerminatorFix = true;
    bool enableRestirDi = true;
    bool enableRtgi = true;
    bool enableHashGrid = true;
    bool enableProgressiveAccum = false;
};

// Plain-data read-only per-frame diagnostics snapshot exposed by Renderer for UI/telemetry.
struct RendererStats {
    float frameTimeMs = 0.0f;
    float fps = 0.0f;
    double vramGB = 0.0;
    std::string_view gpuName{};

    glm::vec3 cameraPosition{ 0.0f };
    glm::vec3 cameraTarget{ 0.0f };

    uint32_t totalMeshlets = 0;
    uint32_t visibleMeshlets = 0;
    uint32_t frustumCulled = 0;
    uint32_t coneCulled = 0;
    uint32_t phase1Occluded = 0;
    uint32_t phase1Visible = 0;
    uint32_t phase2Rescued = 0;
    uint64_t blasUncompactedBytes = 0;
    uint64_t blasCompactedBytes = 0;
    uint32_t hizWidth = 0;
    uint32_t hizHeight = 0;
    uint32_t hizMipCount = 0;
    uint32_t accumSampleCount = 0;
    bool historyValid = false;
    bool rtSupported = false;
    bool blasCompacted = false;
};

} // namespace vpx::renderer
