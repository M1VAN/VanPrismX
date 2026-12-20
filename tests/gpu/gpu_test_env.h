#pragma once

#include <volk.h>

#include "core/logging.h"
#include "rhi/vulkan/context.h"
#include "rhi/vulkan/vk_check.h"

#include <gtest/gtest.h>

#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <random>

namespace vpx::test {

class GpuTestEnvironment final : public ::testing::Environment {
public:
    explicit GpuTestEnvironment(bool enableGpuAv) noexcept
        : m_enableGpuAv(enableGpuAv) {}

    void SetUp() override {
        const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
        std::random_device rd;
        m_tempLogPath = std::filesystem::temp_directory_path() /
            std::format("vpx_gpu_tests_{}_{:08x}.log", tick, rd());
        core::InitLogging(m_tempLogPath.string());

        s_validationErrors.store(0u, std::memory_order_relaxed);

        const rhi::ContextCreateInfo ctxInfo{
            .window = nullptr,
            .appName = "VanPrismX GPU Tests",
            .enableValidationLayers = true,
            .forceValidationInRelease = true,
            .requireValidationLayers = true,
            .enableSyncValidation = !m_enableGpuAv,
            .enableGpuAssistedValidation = m_enableGpuAv,
            .validationErrorCounter = &s_validationErrors
        };

        auto ctxRes = rhi::Context::Create(ctxInfo);
        ASSERT_TRUE(ctxRes.has_value())
            << "Failed to create headless rhi::Context: "
            << rhi::ContextErrorToString(ctxRes.error());
        s_context = std::move(ctxRes.value());
        ASSERT_TRUE(s_context->IsHeadless());

        const VkDevice device = s_context->GetDevice();
        const uint32_t graphicsFamily = s_context->GetQueueFamilies().graphics.value();

        const VkCommandPoolCreateInfo poolInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = graphicsFamily
        };
        const VkResult poolRes = vkCreateCommandPool(device, &poolInfo, nullptr, &s_commandPool);
        VPX_VK_CHECK(poolRes, "vkCreateCommandPool(GpuTestEnv)");
        ASSERT_EQ(poolRes, VK_SUCCESS);

        const VkCommandBufferAllocateInfo allocInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = s_commandPool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1u
        };
        const VkResult cmdRes = vkAllocateCommandBuffers(device, &allocInfo, &s_commandBuffer);
        VPX_VK_CHECK(cmdRes, "vkAllocateCommandBuffers(GpuTestEnv)");
        ASSERT_EQ(cmdRes, VK_SUCCESS);

        const VkSemaphoreTypeCreateInfo timelineType{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
            .initialValue = 0u
        };
        const VkSemaphoreCreateInfo semInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = &timelineType
        };
        const VkResult semRes = vkCreateSemaphore(device, &semInfo, nullptr, &s_timelineSemaphore);
        VPX_VK_CHECK(semRes, "vkCreateSemaphore(GpuTestEnv)");
        ASSERT_EQ(semRes, VK_SUCCESS);
        s_timelineValue = 0u;

#ifndef NDEBUG
        if (vkSetDebugUtilsObjectNameEXT != nullptr) {
            auto nameObj = [device](VkObjectType type, uint64_t handle, const char* name) {
                const VkDebugUtilsObjectNameInfoEXT nameInfo{
                    .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
                    .objectType = type,
                    .objectHandle = handle,
                    .pObjectName = name
                };
                vkSetDebugUtilsObjectNameEXT(device, &nameInfo);
            };
            nameObj(VK_OBJECT_TYPE_COMMAND_POOL, std::bit_cast<uint64_t>(s_commandPool), "GpuTestEnv_CmdPool");
            nameObj(VK_OBJECT_TYPE_COMMAND_BUFFER, std::bit_cast<uint64_t>(s_commandBuffer), "GpuTestEnv_CmdBuf");
            nameObj(VK_OBJECT_TYPE_SEMAPHORE, std::bit_cast<uint64_t>(s_timelineSemaphore), "GpuTestEnv_Timeline");
        }
#endif
    }

    void TearDown() override {
        if (s_context != nullptr && s_context->GetDevice() != VK_NULL_HANDLE) {
            const VkDevice device = s_context->GetDevice();
            VPX_VK_CHECK(vkDeviceWaitIdle(device), "vkDeviceWaitIdle(GpuTestEnv)");

            if (s_timelineSemaphore != VK_NULL_HANDLE) {
                vkDestroySemaphore(device, s_timelineSemaphore, nullptr);
                s_timelineSemaphore = VK_NULL_HANDLE;
            }
            if (s_commandPool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device, s_commandPool, nullptr);
                s_commandPool = VK_NULL_HANDLE;
                s_commandBuffer = VK_NULL_HANDLE;
            }
            s_context->Destroy();
        }
        s_context.reset();

        EXPECT_EQ(s_validationErrors.load(std::memory_order_relaxed), 0u)
            << "Vulkan validation errors occurred during GPU test suite";

        core::ShutdownLogging();
        std::error_code ec;
        std::filesystem::remove(m_tempLogPath, ec);
    }

    [[nodiscard]] static rhi::Context* GetContext() noexcept { return s_context.get(); }
    [[nodiscard]] static VkCommandBuffer GetCommandBuffer() noexcept { return s_commandBuffer; }
    [[nodiscard]] static VkSemaphore GetTimelineSemaphore() noexcept { return s_timelineSemaphore; }
    [[nodiscard]] static uint64_t NextTimelineValue() noexcept { return ++s_timelineValue; }
    [[nodiscard]] static uint32_t GetValidationErrors() noexcept {
        return s_validationErrors.load(std::memory_order_relaxed);
    }

private:
    bool m_enableGpuAv = false;
    std::filesystem::path m_tempLogPath;

    inline static std::unique_ptr<rhi::Context> s_context{};
    inline static VkCommandPool s_commandPool = VK_NULL_HANDLE;
    inline static VkCommandBuffer s_commandBuffer = VK_NULL_HANDLE;
    inline static VkSemaphore s_timelineSemaphore = VK_NULL_HANDLE;
    inline static uint64_t s_timelineValue = 0u;
    inline static std::atomic<uint32_t> s_validationErrors{0u};
};

class GpuTest : public ::testing::Test {
protected:
    void SetUp() override {
        m_ctx = GpuTestEnvironment::GetContext();
        ASSERT_NE(m_ctx, nullptr);
        m_errorsBefore = GpuTestEnvironment::GetValidationErrors();
    }

    void TearDown() override {
        if (m_ctx != nullptr) {
            EXPECT_EQ(GpuTestEnvironment::GetValidationErrors(), m_errorsBefore)
                << "Vulkan validation error(s) emitted during this test";
        }
    }

    rhi::Context* m_ctx = nullptr;
    uint32_t m_errorsBefore = 0u;
};

} // namespace vpx::test
