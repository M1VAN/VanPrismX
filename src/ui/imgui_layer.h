#pragma once

#include <volk.h>

#include <cstdint>
#include <expected>
#include <memory>
#include <string_view>

namespace vpx::core {
class Window;
} // namespace vpx::core

namespace vpx::rhi {
class Context;
class Swapchain;
} // namespace vpx::rhi

namespace vpx::ui {

enum class UiError : uint8_t {
    InvalidContextOrWindow,
    DescriptorPoolCreationFailed,
    BackendInitFailed
};

[[nodiscard]] std::string_view UiErrorToString(UiError error) noexcept;

struct UiCreateInfo {
    const core::Window* window = nullptr;
    const rhi::Context* context = nullptr;
    const rhi::Swapchain* swapchain = nullptr;
    bool enableDarkTheme = true;
    bool enableDocking = true;
    bool enableViewports = false;
};

struct CameraDiagnosticsInfo {
  int mode = 0; // 0 - Orbit, 1 = Fly
  float posX = 0.0f, posY = 0.0f, posZ = 0.0f;
  float targetX = 0.0f, targetY = 0.0f, targetZ = 0.0f;
  float moveSpeed = 4.0f;
  float mouseSensitivity = 0.15f;
  bool requestReset = false;
};

struct CullingDiagnosticsInfo {
    uint32_t totalMeshlets = 0;
    uint32_t visibleMeshlets = 0;
    uint32_t frustumCulled = 0;
    uint32_t coneCulled = 0;
    uint32_t phase1Occluded = 0;
    uint32_t phase1Visible = 0;
    uint32_t phase2Rescued = 0;
    uint32_t hizWidth = 0;
    uint32_t hizHeight = 0;
    uint32_t hizMipCount = 0;
    bool historyValid = false;
    bool enableFrustum = true;
    bool enableCone = true;
    bool enableHiZ = true;
    bool enableTwoPhase = true;
    bool freezeCullingView = false;
};

struct RenderDiagnosticsInfo {
    uint32_t debugMode = 0;   // 0..8 PBR, 9..10 Hi-Z, 11 RT Shadow Mask, 15 RT MASK Heatmap
    uint32_t toneMapMode = 0; // 0: Khronos PBR Neutral, 1: AgX, 2: ACES
    float exposureEV = 0.0f;  // [-4.0, +4.0]
    int32_t hizMipPreview = -1; // -1: off, [0 .. hizMipCount - 1]: inspected mip level
    uint32_t hizMipCount = 0;
};

struct RtDiagnosticsInfo {
    uint64_t blasUncompactedBytes = 0;
    uint64_t blasCompactedBytes = 0;
    uint32_t accumSampleCount = 0;
    float sunIntensity = 3.0f;
    float sunDiskAngleDeg = 0.0f;
    float terminatorFixStrength = 0.5f;
    bool rtSupported = false;
    bool blasCompacted = false;
    bool enableRtShadows = true;
    bool enableTerminatorFix = true;
    bool enableRestirDi = true;
    bool enableRtgi = true;
    bool enableHashGrid = true;
    bool enableProgressiveAccum = false;
};

class ImGuiLayer final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit ImGuiLayer(PrivateToken) noexcept;
    ~ImGuiLayer() { Shutdown(); }

    // Move-only RAII semantics
    ImGuiLayer(const ImGuiLayer&) = delete;
    ImGuiLayer& operator=(const ImGuiLayer&) = delete;

    ImGuiLayer(ImGuiLayer&& other) noexcept;
    ImGuiLayer& operator=(ImGuiLayer&& other) noexcept;

    // Factory Method
    [[nodiscard]] static std::expected<std::unique_ptr<ImGuiLayer>, UiError>
    Create(const UiCreateInfo& info) noexcept;

    void Shutdown() noexcept;

    // Per-Frame Execution
    void BeginFrame() noexcept;
    void EndFrame() noexcept;
    void Render(VkCommandBuffer cmd) noexcept;

    // Multi-Viewport OS Window Update (Called after swapchain presentation)
    void UpdatePlatformWindows() noexcept;

    // Live UI input capture & scroll queries (populated after BeginFrame())
    [[nodiscard]] bool WantCaptureMouse() const noexcept;
    [[nodiscard]] bool WantCaptureKeyboard() const noexcept;
    [[nodiscard]] float GetMouseWheelDelta() const noexcept;

    // Diagnostics / Metrics Overlay
    void DrawDiagnostics(
        float frameTimeMs,
        float fps,
        double vramGB,
        std::string_view gpuName,
        CameraDiagnosticsInfo* cameraInfo = nullptr,
        CullingDiagnosticsInfo* cullingInfo = nullptr,
        RenderDiagnosticsInfo* renderInfo = nullptr,
        RtDiagnosticsInfo* rtInfo = nullptr
    ) noexcept;

private:
    [[nodiscard]] std::expected<void, UiError> InitInternal(const UiCreateInfo& info) noexcept;
    [[nodiscard]] std::expected<void, UiError> CreateDescriptorPool() noexcept;
    void ApplyModernDarkTheme() noexcept;

    const rhi::Context* m_context = nullptr;
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    bool m_viewportsEnabled = false;
    bool m_contextCreated = false;
    bool m_glfwInitialized = false;
    bool m_vulkanInitialized = false;
};

} // End of namespace vpx::ui
