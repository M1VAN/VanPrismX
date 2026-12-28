#pragma once

// Include volk before Vulkan or VMA!
#include <volk.h>

#include "core/platform/window.h"
#include "rhi/vulkan/validation.h"

#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include <vk_mem_alloc.h>

#include <atomic>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace vpx::rhi {

enum class ContextError : uint8_t {
    VolkInitFailed,
    InstanceCreationFailed,
    ValidationLayerMissing,
    DebugMessengerFailed,
    SurfaceCreationFailed,
    NoSuitableGpuFound,
    LogicalDeviceCreationFailed,
    AllocatorInitFailed
};

[[nodiscard]] std::string_view ContextErrorToString(ContextError error) noexcept;

struct ContextCreateInfo {
    const core::Window* window = nullptr;
    std::span<const char* const> requiredInstanceExtensions{};
    std::string_view appName = "VanPrismX Engine";
    bool enableValidationLayers = true;
    bool forceValidationInRelease = false;
    bool requireValidationLayers = false;
    bool enableSyncValidation = false;
    bool enableGpuAssistedValidation = false;
    bool enableShaderPrintf = false;
    bool enableRayTracing = true;
    std::atomic<uint32_t>* validationErrorCounter = nullptr;
};

struct QueueFamilyIndices {
    std::optional<uint32_t> graphics;
    std::optional<uint32_t> present;
    std::optional<uint32_t> compute;
    std::optional<uint32_t> transfer;

    [[nodiscard]] bool IsComplete() const noexcept {
        return graphics.has_value() && present.has_value() &&
               compute.has_value() && transfer.has_value();
    }
};

struct GpuRayTracingInfo {
    uint64_t maxGeometryCount = 0;
    uint64_t maxInstanceCount = 0;
    uint64_t maxPrimitiveCount = 0;
    uint32_t minScratchOffsetAlignment = 256u;  // Overridden from VkPhysicalDeviceAccelerationStructurePropertiesKHR
    bool rayQuerySupported = false;             // AS + DeferredHostOps + RayQuery all enabled
    bool maintenance1Supported = false;         // VK_KHR_ray_tracing_maintenance1
    bool positionFetchSupported = false;        // VK_KHR_ray_tracing_position_fetch
};

struct GpuDeviceInfo {
    std::string name;
    VkPhysicalDeviceType deviceType{VK_PHYSICAL_DEVICE_TYPE_OTHER};
    uint32_t driverVersion{0};
    uint32_t apiVersion{0};
    VkDeviceSize vramBytes{0};
    float maxSamplerAnisotropy{1.0f};
    VkDeviceSize optimalBufferCopyOffsetAlignment{16};
    uint32_t maxBindlessTextures{0};
    uint32_t maxBindlessSamplers{0};
    uint32_t maxMeshWorkGroupCountX{65535};
    bool textureCompressionBC{false};
    bool samplerFilterMinmax{false};
    bool r32FloatFilterMinmax{false};
    bool quadOperationsInAllStages{false};
    GpuRayTracingInfo rayTracing{};
};

class Context final {
private:
    struct PrivateToken { explicit PrivateToken() = default; };

public:
    explicit Context(PrivateToken) noexcept {}

    // Factory Method: Returns either a fully valid Context OR a ContextError
    [[nodiscard]] static std::expected<std::unique_ptr<Context>, ContextError>
    Create(const ContextCreateInfo& info) noexcept;

    ~Context() { Destroy(); }

    // Move-only RAII semantics
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    Context(Context&& other) noexcept;
    Context& operator=(Context&& other) noexcept;

    void Destroy() noexcept;

    // Vulkan & VMA Handle Getters
    [[nodiscard]] VkInstance GetInstance() const noexcept { return m_instance; }
    [[nodiscard]] VkPhysicalDevice GetPhysicalDevice() const noexcept { return m_physicalDevice; }
    [[nodiscard]] VkDevice GetDevice() const noexcept { return m_device; }
    [[nodiscard]] VkSurfaceKHR GetSurface() const noexcept { return m_surface; }
    [[nodiscard]] VmaAllocator GetAllocator() const noexcept { return m_allocator; }

    // Queue Getters
    [[nodiscard]] VkQueue GetGraphicsQueue() const noexcept { return m_graphicsQueue; }
    [[nodiscard]] VkQueue GetPresentQueue() const noexcept { return m_presentQueue; }
    [[nodiscard]] VkQueue GetComputeQueue() const noexcept { return m_computeQueue; }
    [[nodiscard]] VkQueue GetTransferQueue() const noexcept { return m_transferQueue; }

    [[nodiscard]] const QueueFamilyIndices& GetQueueFamilies() const noexcept { return m_queueFamilies; }
    [[nodiscard]] const GpuDeviceInfo& GetGpuInfo() const noexcept { return m_gpuInfo; }
    [[nodiscard]] bool IsHeadless() const noexcept { return m_headless; }
    [[nodiscard]] uint32_t GetValidationErrorCount() const noexcept {
        return m_validation.GetErrorCount();
    }

    // Returns a mutex ONLY when m_transferQueue aliases m_graphicsQueue or m_presentQueue (e.g. Lavapipe CI).
    // Returns nullptr on GPUs with a dedicated transfer queue family (zero-cost on RTX).
    [[nodiscard]] std::mutex* GetSharedQueueSubmitMutex() const noexcept {
        return (m_transferQueue != VK_NULL_HANDLE &&
                (m_transferQueue == m_graphicsQueue || m_transferQueue == m_presentQueue))
            ? &m_sharedQueueMutex
            : nullptr;
    }

private:
    [[nodiscard]] std::expected<void, ContextError> InitInternal(const ContextCreateInfo& info) noexcept;
    [[nodiscard]] std::expected<void, ContextError> CreateInstance(const ContextCreateInfo& info) noexcept;
    bool CreateSurface(const core::Window& window) noexcept;
    bool SelectPhysicalDevice() noexcept;
    bool CreateLogicalDevice() noexcept;
    bool InitAllocator() noexcept;
    void AuditVmaZeroLeaksBeforeDestroy() const noexcept;

    VkInstance m_instance = VK_NULL_HANDLE;
    VkSurfaceKHR m_surface = VK_NULL_HANDLE;
    VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;
    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;

    QueueFamilyIndices m_queueFamilies;
    GpuDeviceInfo m_gpuInfo;

    VkQueue m_graphicsQueue = VK_NULL_HANDLE;
    VkQueue m_presentQueue  = VK_NULL_HANDLE;
    VkQueue m_computeQueue  = VK_NULL_HANDLE;
    VkQueue m_transferQueue = VK_NULL_HANDLE;

    ValidationLayer m_validation;
    std::atomic<uint32_t>* m_externalValidationErrorCounter = nullptr;
    mutable std::mutex m_sharedQueueMutex;
    bool m_headless = false;
    bool m_enableRayTracing = true;
};

} // End of namespace vpx::rhi
