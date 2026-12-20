#include "renderer/scene/camera.h"

#include <gtest/gtest.h>
#include <glm/glm.hpp>

#include <cstddef>

namespace {

[[nodiscard]] bool IsSphereInFrustum(
    const vpx::renderer::FrustumPlanes& planes,
    const glm::vec3& center,
    float radius
) noexcept {
    for (const auto& plane : planes) {
        const float dist = glm::dot(glm::vec3(plane), center) + plane.w;
        if (dist < -radius) {
            return false;
        }
    }
    return true;
}

TEST(CameraTest, ReverseZProjectionMapsNearToOneAndFarToZero) {
    const vpx::renderer::CameraCreateInfo info{
        .mode = vpx::renderer::CameraMode::Fly,
        .position = { 0.0f, 0.0f, 0.0f },
        .target = { 0.0f, 0.0f, -1.0f },
        .fovDegrees = 60.0f,
        .nearPlane = 0.1f,
        .farPlane = 1000.0f,
        .aspect = 16.0f / 9.0f
    };
    const vpx::renderer::Camera cam(info);
    const glm::mat4& proj = cam.GetProjectionMatrix();

    // Vulkan Y-flip convention
    EXPECT_LT(proj[1][1], 0.0f);

    const auto projectDepth = [&proj](float viewZ) -> float {
        const glm::vec4 clip = proj * glm::vec4(0.0f, 0.0f, viewZ, 1.0f);
        return clip.z / clip.w;
    };

    EXPECT_NEAR(projectDepth(-info.nearPlane), 1.0f, 1e-5f);
    EXPECT_NEAR(projectDepth(-info.farPlane), 0.0f, 1e-5f);

    const glm::mat4 prod = cam.GetInverseViewProjectionMatrix() * cam.GetViewProjectionMatrix();
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            const float expected = (c == r) ? 1.0f : 0.0f;
            EXPECT_NEAR(prod[c][r], expected, 1e-3f);
        }
    }
}

TEST(CameraTest, FrustumPlanesAreNormalizedAndClassifySpheresCorrectly) {
    const vpx::renderer::CameraCreateInfo info{
        .mode = vpx::renderer::CameraMode::Fly,
        .position = { 0.0f, 0.0f, 0.0f },
        .target = { 0.0f, 0.0f, -1.0f },
        .fovDegrees = 60.0f,
        .nearPlane = 0.1f,
        .farPlane = 1000.0f,
        .aspect = 16.0f / 9.0f
    };
    const vpx::renderer::Camera cam(info);
    const vpx::renderer::FrustumPlanes planes = cam.GetFrustumPlanes();

    for (size_t i = 0; i < planes.size(); ++i) {
        const float normalLen = glm::length(glm::vec3(planes[i]));
        EXPECT_NEAR(normalLen, 1.0f, 1e-5f) << "Plane " << i << " is not unit length";
    }

    EXPECT_TRUE(IsSphereInFrustum(planes, { 0.0f, 0.0f, -10.0f }, 1.0f));
    EXPECT_FALSE(IsSphereInFrustum(planes, { 0.0f, 0.0f, 10.0f }, 1.0f));
    EXPECT_FALSE(IsSphereInFrustum(planes, { 0.0f, 0.0f, -2000.0f }, 1.0f));
    EXPECT_FALSE(IsSphereInFrustum(planes, { 500.0f, 0.0f, -10.0f }, 1.0f));
    EXPECT_FALSE(IsSphereInFrustum(planes, { -500.0f, 0.0f, -10.0f }, 1.0f));
    EXPECT_FALSE(IsSphereInFrustum(planes, { 0.0f, 500.0f, -10.0f }, 1.0f));
    EXPECT_FALSE(IsSphereInFrustum(planes, { 0.0f, -500.0f, -10.0f }, 1.0f));
    EXPECT_TRUE(IsSphereInFrustum(planes, { 0.0f, 0.0f, -0.05f }, 0.2f));
}

TEST(CameraTest, OrbitToFlyTransitionPreservesPositionAndForward) {
    const vpx::renderer::CameraCreateInfo info{
        .mode = vpx::renderer::CameraMode::Orbit,
        .position = { 3.0f, 2.0f, 5.0f },
        .target = { 0.0f, 0.5f, 0.0f },
        .fovDegrees = 45.0f,
        .nearPlane = 0.1f,
        .farPlane = 1000.0f,
        .aspect = 16.0f / 9.0f
    };
    vpx::renderer::Camera cam(info);
    const glm::vec3 posBefore = cam.GetPosition();
    const glm::vec3 fwdBefore = cam.GetForward();

    cam.SetMode(vpx::renderer::CameraMode::Fly);
    EXPECT_EQ(cam.GetMode(), vpx::renderer::CameraMode::Fly);
    EXPECT_LT(glm::length(cam.GetPosition() - posBefore), 1e-5f);
    EXPECT_GT(glm::dot(cam.GetForward(), fwdBefore), 0.9999f);

    cam.SetMode(vpx::renderer::CameraMode::Orbit);
    EXPECT_EQ(cam.GetMode(), vpx::renderer::CameraMode::Orbit);
    EXPECT_LT(glm::length(cam.GetPosition() - posBefore), 1e-5f);
    EXPECT_GT(glm::dot(cam.GetForward(), fwdBefore), 0.9999f);

    // Near ±89° pitch guards gimbal-clamp sign/continuity issues
    for (const float targetY : { 10.0f, -10.0f }) {
        const vpx::renderer::CameraCreateInfo steepInfo{
            .mode = vpx::renderer::CameraMode::Orbit,
            .position = { 0.0f, 0.2f, 0.2f },
            .target = { 0.0f, targetY, 0.0f },
            .fovDegrees = 45.0f,
            .nearPlane = 0.1f,
            .farPlane = 1000.0f,
            .aspect = 16.0f / 9.0f
        };
        vpx::renderer::Camera steepCam(steepInfo);
        const glm::vec3 steepPos = steepCam.GetPosition();
        const glm::vec3 steepFwd = steepCam.GetForward();

        steepCam.SetMode(vpx::renderer::CameraMode::Fly);
        EXPECT_LT(glm::length(steepCam.GetPosition() - steepPos), 1e-5f);
        EXPECT_GT(glm::dot(steepCam.GetForward(), steepFwd), 0.999f);

        steepCam.SetMode(vpx::renderer::CameraMode::Orbit);
        EXPECT_LT(glm::length(steepCam.GetPosition() - steepPos), 1e-5f);
        EXPECT_GT(glm::dot(steepCam.GetForward(), steepFwd), 0.999f);
    }
}

} // namespace
