#include "renderer/scene/camera.h"
#include "core/platform/window.h"

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <algorithm>
#include <cmath>

namespace vpx::renderer {

Camera::Camera(const CameraCreateInfo& info) noexcept
    : m_mode(info.mode)
    , m_position(info.position)
    , m_target(info.target)
    , m_fovDegrees(info.fovDegrees)
    , m_aspect(info.aspect)
    , m_nearPlane(info.nearPlane)
    , m_farPlane(info.farPlane)
    , m_moveSpeed(info.moveSpeed)
    , m_mouseSensitivity(info.mouseSensitivity)
    , m_zoomSpeed(info.zoomSpeed) {

    m_orbitDistance = glm::length(m_position - m_target);
    if (m_orbitDistance < 0.001f) m_orbitDistance = 1.0f;

    m_forward = glm::normalize(m_target - m_position);
    UpdateAnglesFromVectors();
    UpdateMatrices();
}

void Camera::SetMode(CameraMode mode) noexcept {
    if (m_mode == mode) return;

    if (mode == CameraMode::Orbit) {
        // Transition from Fly to Orbit: Set target in front of current forward direction
        m_target = m_position + m_forward * m_orbitDistance;
        UpdateAnglesFromVectors();
    }

    m_mode = mode;
    m_isFirstMouse = true;
}

void Camera::Update(const core::Window& window, float deltaTime) noexcept {
    // Input Isolation: If Dear ImGui wants input, ignore camera controls
    ImGuiIO& io = ImGui::GetIO();
    if (io.WantCaptureMouse || io.WantCaptureKeyboard) {
        m_isFirstMouse = true;
        return;
    }

    // 2. Mouse Wheel Zoom in Orbit Mode
    if (m_mode == CameraMode::Orbit && std::abs(io.MouseWheel) > 0.01f) {
        m_orbitDistance -= io.MouseWheel * m_zoomSpeed;
        m_orbitDistance = std::max(0.1f, m_orbitDistance);

        float yawRad = glm::radians(m_yaw);
        float pitchRad = glm::radians(m_pitch);
        m_position.x = m_target.x + m_orbitDistance * std::cos(pitchRad) * std::cos(yawRad);
        m_position.y = m_target.y + m_orbitDistance * std::sin(pitchRad);
        m_position.z = m_target.z + m_orbitDistance * std::cos(pitchRad) * std::sin(yawRad);
        m_forward = glm::normalize(m_target - m_position);
    }


    if (m_mode == CameraMode::Orbit) {
        ProcessOrbitInput(window, deltaTime);
    } else {
        ProcessFlyInput(window, deltaTime);
    }

    UpdateMatrices();
}

void Camera::ProcessOrbitInput(const core::Window& window, float deltaTime) noexcept {
    (void)deltaTime;
    GLFWwindow* handle = window.GetGlfwWindow();
    if (!handle) return;


    double mouseX = 0.0, mouseY = 0.0;
    glfwGetCursorPos(handle, &mouseX, &mouseY);

    if (m_isFirstMouse) {
        m_lastMouseX = mouseX;
        m_lastMouseY = mouseY;
        m_isFirstMouse = false;
        return;
    }

    double deltaX = mouseX - m_lastMouseX;
    double deltaY = m_lastMouseY - mouseY; // Inverted Y for natural pitch
    m_lastMouseX = mouseX;
    m_lastMouseY = mouseY;

    bool leftDown   = (glfwGetMouseButton(handle, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS);
    bool rightDown  = (glfwGetMouseButton(handle, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS);
    bool middleDown = (glfwGetMouseButton(handle, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS);

    // Orbit Rotation (Left or Right Click Drag)
    if (leftDown || rightDown) {
        m_yaw += static_cast<float>(deltaX) * m_mouseSensitivity;
        m_pitch += static_cast<float>(deltaY) * m_mouseSensitivity;
        m_pitch = std::clamp(m_pitch, -89.0f, 89.0f); // Prevent gimbal lock

        // Calculate Position on Sphere around Target
        float yawRad = glm::radians(m_yaw);
        float pitchRad = glm::radians(m_pitch);

        m_position.x = m_target.x + (m_orbitDistance * std::cos(pitchRad) * std::cos(yawRad));
        m_position.y = m_target.y + (m_orbitDistance * std::sin(pitchRad));
        m_position.z = m_target.z + (m_orbitDistance * std::cos(pitchRad) * std::sin(yawRad));

        m_forward = glm::normalize(m_target - m_position);
        m_right = glm::normalize(glm::cross(m_forward, glm::vec3(0.0f, 1.0f, 0.0f)));
        m_up = glm::normalize(glm::cross(m_right, m_forward));
    }
    // Pan Translation (Middle Click Drag)
    else if (middleDown) {
        float panSpeed = 0.002f * m_orbitDistance;
        glm::vec3 panOffset = (-m_right * static_cast<float>(deltaX) + m_up * static_cast<float>(deltaY)) * panSpeed;
        m_position += panOffset;
        m_target += panOffset;
    }
}

void Camera::ProcessFlyInput(const core::Window& window, float deltaTime) noexcept {
    GLFWwindow* handle = window.GetGlfwWindow();
    if (!handle) return;

    double mouseX = 0.0, mouseY = 0.0;
    glfwGetCursorPos(handle, &mouseX, &mouseY);

    if (m_isFirstMouse) {
        m_lastMouseX = mouseX;
        m_lastMouseY = mouseY;
        m_isFirstMouse = false;
        return;
    }

    double deltaX = mouseX - m_lastMouseX;
    double deltaY = m_lastMouseY - mouseY;
    m_lastMouseX = mouseX;
    m_lastMouseY = mouseY;

    // Mouse Look (Right Click Drag)
    if (glfwGetMouseButton(handle, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS) {
        m_yaw += static_cast<float>(deltaX) * m_mouseSensitivity;
        m_pitch += static_cast<float>(deltaY) * m_mouseSensitivity;
        m_pitch = std::clamp(m_pitch, -89.0f, 89.0f);
        UpdateVectorsFromAngles();
    }

    // Keyboard WASD Flight
    float speed = m_moveSpeed;
    if (glfwGetKey(handle, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) {
        speed *= 2.5f; // Sprint boost
    }

    float velocity = speed * deltaTime;

    if (glfwGetKey(handle, GLFW_KEY_W) == GLFW_PRESS) m_position += m_forward * velocity;
    if (glfwGetKey(handle, GLFW_KEY_S) == GLFW_PRESS) m_position -= m_forward * velocity;
    if (glfwGetKey(handle, GLFW_KEY_D) == GLFW_PRESS) m_position += m_right * velocity;
    if (glfwGetKey(handle, GLFW_KEY_A) == GLFW_PRESS) m_position -= m_right * velocity;
    if (glfwGetKey(handle, GLFW_KEY_SPACE) == GLFW_PRESS || glfwGetKey(handle, GLFW_KEY_E) == GLFW_PRESS) {
        m_position += glm::vec3(0.0f, 1.0f, 0.0f) * velocity;
    }
    if (glfwGetKey(handle, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS || glfwGetKey(handle, GLFW_KEY_Q) == GLFW_PRESS) {
        m_position -= glm::vec3(0.0f, 1.0f, 0.0f) * velocity;
    }


    m_target = m_position + m_forward * m_orbitDistance;
}

void Camera::UpdateVectorsFromAngles() noexcept {
    glm::vec3 front;
    front.x = std::cos(glm::radians(m_yaw)) * std::cos(glm::radians(m_pitch));
    front.y = std::sin(glm::radians(m_pitch));
    front.z = std::sin(glm::radians(m_yaw)) * std::cos(glm::radians(m_pitch));

    m_forward = glm::normalize(front);
    m_right = glm::normalize(glm::cross(m_forward, glm::vec3(0.0f, 1.0f, 0.0f)));
    m_up = glm::normalize(glm::cross(m_right, m_forward));
}

void Camera::UpdateAnglesFromVectors() noexcept {
    glm::vec3 dir = glm::normalize(m_target - m_position);
    m_pitch = glm::degrees(std::asin(std::clamp(dir.y, -1.0f, 1.0f)));
    m_yaw = glm::degrees(std::atan2(dir.z, dir.x));
    UpdateVectorsFromAngles();
}

void Camera::UpdateMatrices() noexcept {
    m_viewMatrix = glm::lookAt(m_position, m_position + m_forward, m_up);
    // Reverse-Z: near plane maps to 1.0, far plane to 0.0
    m_projectionMatrix = glm::perspectiveRH_ZO(glm::radians(m_fovDegrees), m_aspect, m_farPlane, m_nearPlane);
    m_projectionMatrix[1][1] *= -1.0f; // Invert Y for Vulkan

    m_viewProjectionMatrix = m_projectionMatrix * m_viewMatrix;
    m_inverseViewMatrix = glm::inverse(m_viewMatrix);
    m_inverseProjectionMatrix = glm::inverse(m_projectionMatrix);
    m_inverseViewProjectionMatrix = glm::inverse(m_viewProjectionMatrix);
}

FrustumPlanes Camera::GetFrustumPlanes() const noexcept {
    // Extract row vectors from the column-major view-projection matrix
    const glm::vec4 row0{ m_viewProjectionMatrix[0][0], m_viewProjectionMatrix[1][0], m_viewProjectionMatrix[2][0], m_viewProjectionMatrix[3][0] };
    const glm::vec4 row1{ m_viewProjectionMatrix[0][1], m_viewProjectionMatrix[1][1], m_viewProjectionMatrix[2][1], m_viewProjectionMatrix[3][1] };
    const glm::vec4 row2{ m_viewProjectionMatrix[0][2], m_viewProjectionMatrix[1][2], m_viewProjectionMatrix[2][2], m_viewProjectionMatrix[3][2] };
    const glm::vec4 row3{ m_viewProjectionMatrix[0][3], m_viewProjectionMatrix[1][3], m_viewProjectionMatrix[2][3], m_viewProjectionMatrix[3][3] };

    FrustumPlanes planes{};
    // extraction for Reverse-Z [0.0 (far), 1.0 (near)]
    planes[0] = row3 + row0;
    planes[1] = row3 - row0;
    planes[2] = row3 + row1;
    planes[3] = row3 - row1;
    planes[4] = row3 - row2;
    planes[5] = row2;

    // Normalize each plane equation (A*x + B*y + C*z + D = 0 -> |A,B,C| = 1)
    for (auto& plane : planes) {
        const float len = glm::length(glm::vec3(plane));
        plane /= (len > 0.0f) ? len : 1.0f;
    }

    return planes;
}

void Camera::SetAspect(float aspect) noexcept {
    if (aspect > 0.0f) {
        m_aspect = aspect;
        UpdateMatrices();
    }
}

void Camera::SetFov(float fovDegrees) noexcept {
    m_fovDegrees = fovDegrees;
    UpdateMatrices();
}

void Camera::SetClipPlanes(float nearPlane, float farPlane) noexcept {
    m_nearPlane = nearPlane;
    m_farPlane = farPlane;
    UpdateMatrices();
}

void Camera::SetPosition(const glm::vec3& position) noexcept {
    m_position = position;
    m_orbitDistance = glm::length(m_position - m_target);
    UpdateAnglesFromVectors();
    UpdateMatrices();
}

void Camera::SetTarget(const glm::vec3& target) noexcept {
    m_target = target;
    m_orbitDistance = glm::length(m_position - m_target);
    UpdateAnglesFromVectors();
    UpdateMatrices();
}

void Camera::LookAt(const glm::vec3& position, const glm::vec3& target, const glm::vec3& up) noexcept {
    m_position = position;
    m_target = target;
    m_orbitDistance = glm::length(m_position - m_target);
    m_forward = glm::normalize(m_target - m_position);
    m_right = glm::normalize(glm::cross(m_forward, up));
    m_up = glm::normalize(glm::cross(m_right, m_forward));
    UpdateAnglesFromVectors();
    UpdateMatrices();
}
} // End of namespace vpx::renderer
