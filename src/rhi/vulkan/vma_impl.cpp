#include "core/logging.h"

#include <volk.h>

#include <cstdlib>

// Override VMA_ASSERT so VMA leak/invariant checks stay active even in RelWithDebInfo (-DNDEBUG).
// WHY no VMA_DEBUG_MARGIN / VMA_DEBUG_DETECT_CORRUPTION: VMA v3.4.0's VmaBlockMetadata_TLSF::Free()
// skips coalescing any preceding free alignment gap whose size equals VMA_DEBUG_MARGIN
// (`prev->size != debugMargin`), leaving m_NullBlock->offset != 0 and falsely firing
// VMA_ASSERT_LEAK(m_pMetadata->IsEmpty()) on shutdown even when allocationCount == 0.
#if !defined(NDEBUG) || defined(VPX_VMA_SANITIZER)
    #define VMA_DEBUG_INITIALIZE_ALLOCATIONS 1
    #define VMA_ASSERT(expr)                                                     \
        do {                                                                     \
            if (!(expr)) {                                                       \
                VPX_LOG_FATAL(RHI, "VMA_ASSERT failed: {}", #expr);              \
                ::vpx::core::FlushLogging();                                     \
                std::abort();                                                    \
            }                                                                    \
        } while (0)
#endif

#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#define VMA_IMPLEMENTATION

#ifdef _MSC_VER
    // WHY: Our VMA_ASSERT override calls [[noreturn]] std::abort(), triggering C4702 after VMA_ASSERT(0) inside VMA.
    #pragma warning(push)
    #pragma warning(disable: 4702)
#endif
#include <vk_mem_alloc.h>
#ifdef _MSC_VER
    #pragma warning(pop)
#endif
