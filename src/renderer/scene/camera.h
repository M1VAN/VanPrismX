#pragma once

#define GLM_FORCE_RADIANS
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <array>
#include <cstdint>

namespace vpx::core { struct InputState; }

namespace vpx::renderer {

enum class CameraMode : uint8_t {
    Orbit, // Arcball rotation around target point
    Fly,   // First-person free fly (WASD + mouse look)
};

struct CameraCreateInfo {
    CameraMode mode = CameraMode::Orbit; // Default one is Orbit
    glm::vec3 position{ 0.0f, 1.5f, 3.5f };
    glm::vec3 target{ 0.0f, 0.0f, 0.0f };
    float fovDegrees = 45.0f;
    float nearPlane = 0.1f;
    float farPlane = 10000.0f;
    float aspect = 16.0f / 9.0f;
    float moveSpeed = 4.0f;
    float mouseSensitivity = 0.15f;
    float zoomSpeed = 0.5f;
};

using FrustumPlanes = std::array<glm::vec4, 6>;

class Camera final {
public:
    explicit Camera(const CameraCreateInfo& info = {}) noexcept;

    // Mode Management
    void SetMode(CameraMode mode) noexcept;
    [[nodiscard]] CameraMode GetMode() const noexcept { return m_mode; }

    // Per-Frame Update (Platform-agnostic input snapshot with UI capture isolation)
    void Update(const core::InputState& input, float deltaTime) noexcept;

    // Aspect Ratio & Viewport Resizing
    void SetAspect(float aspect) noexcept;
    void SetFov(float fovDegrees) noexcept;
    void SetClipPlanes(float nearPlane, float farPlane) noexcept;

    // Direct Position & Target Control
    void SetPosition(const glm::vec3& position) noexcept;
    void SetTarget(const glm::vec3& target) noexcept;
    void LookAt(const glm::vec3& position, const glm::vec3& target, const glm::vec3& up = {0.0f, 1.0f, 0.0f}) noexcept;

    // Speeds & Controls
    void SetMoveSpeed(float speed) noexcept { m_moveSpeed = speed; }
    void SetSensitivity(float sensitivity) noexcept { m_mouseSensitivity = sensitivity; }

    // Matrix Getters
    [[nodiscard]] const glm::mat4& GetViewMatrix() const noexcept { return m_viewMatrix; }
    [[nodiscard]] const glm::mat4& GetProjectionMatrix() const noexcept { return m_projectionMatrix; }
    [[nodiscard]] const glm::mat4& GetViewProjectionMatrix() const noexcept { return m_viewProjectionMatrix; }
    [[nodiscard]] const glm::mat4& GetInverseViewMatrix() const noexcept { return m_inverseViewMatrix; }
    [[nodiscard]] const glm::mat4& GetInverseProjectionMatrix() const noexcept { return m_inverseProjectionMatrix; }
    [[nodiscard]] const glm::mat4& GetInverseViewProjectionMatrix() const noexcept { return m_inverseViewProjectionMatrix; }

    // Frustum & Clipping
    [[nodiscard]] FrustumPlanes GetFrustumPlanes() const noexcept;

    // Vector Getters
    [[nodiscard]] const glm::vec3& GetPosition() const noexcept { return m_position; }
    [[nodiscard]] const glm::vec3& GetTarget() const noexcept { return m_target; }
    [[nodiscard]] const glm::vec3& GetForward() const noexcept { return m_forward; }
    [[nodiscard]] const glm::vec3& GetRight() const noexcept { return m_right; }
    [[nodiscard]] const glm::vec3& GetUp() const noexcept { return m_up; }

    // Speed & Controls Getters
    [[nodiscard]] float GetMoveSpeed() const noexcept { return m_moveSpeed; }
    [[nodiscard]] float GetSensitivity() const noexcept { return m_mouseSensitivity; }

    // Lens & Clip Plane Getters
    [[nodiscard]] float GetNearPlane() const noexcept { return m_nearPlane; }
    [[nodiscard]] float GetFarPlane() const noexcept { return m_farPlane; }

private:
    void UpdateMatrices() noexcept;
    void UpdateVectorsFromAngles() noexcept;
    void UpdateAnglesFromVectors() noexcept;
    [[nodiscard]] bool ComputeMouseDelta(double cursorX, double cursorY, double& outDeltaX, double& outDeltaY) noexcept;

    void ProcessOrbitInput(const core::InputState& input, float deltaTime) noexcept;
    void ProcessFlyInput(const core::InputState& input, float deltaTime) noexcept;

    CameraMode m_mode = CameraMode::Orbit;

    // Coordinates & Angles
    glm::vec3 m_position{ 0.0f, 1.5f, 3.5f };
    glm::vec3 m_target{ 0.0f, 0.0f, 0.0f };
    glm::vec3 m_forward{ 0.0f, 0.0f, -1.0f };
    glm::vec3 m_right{ 1.0f, 0.0f, 0.0f };
    glm::vec3 m_up{ 0.0f, 1.0f, 0.0f };

    float m_yaw = -90.0f;
    float m_pitch = 0.0f;
    float m_orbitDistance = 3.5f;

    // Lens & Frustum
    float m_fovDegrees = 45.0f;
    float m_aspect = 16.0f / 9.0f;
    float m_nearPlane = 0.1f;
    float m_farPlane = 10000.0f;

    // Speeds & Sensitivities
    float m_moveSpeed = 4.0f;
    float m_mouseSensitivity = 0.15f;
    float m_zoomSpeed = 0.5f;

    // Mouse Tracking State
    double m_lastMouseX = 0.0;
    double m_lastMouseY = 0.0;
    bool m_isFirstMouse = true;

    // Precomputed Matrices
    glm::mat4 m_viewMatrix{ 1.0f };
    glm::mat4 m_projectionMatrix{ 1.0f };
    glm::mat4 m_viewProjectionMatrix{ 1.0f };
    glm::mat4 m_inverseViewMatrix{ 1.0f };
    glm::mat4 m_inverseProjectionMatrix{ 1.0f };
    glm::mat4 m_inverseViewProjectionMatrix{ 1.0f };
};

} // End of namespace vpx::renderer
