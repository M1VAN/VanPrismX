#pragma once

#include <cstddef>

#if defined(__SANITIZE_ADDRESS__)
    #ifndef VPX_ASAN_ACTIVE
        #define VPX_ASAN_ACTIVE 1
    #endif
#elif defined(__has_feature)
    #if __has_feature(address_sanitizer)
        #ifndef VPX_ASAN_ACTIVE
            #define VPX_ASAN_ACTIVE 1
        #endif
    #endif
#endif

#ifdef VPX_ASAN_ACTIVE
    #include <sanitizer/asan_interface.h>
    #define VPX_ASAN_POISON(addr, size)   ASAN_POISON_MEMORY_REGION((addr), (size))
    #define VPX_ASAN_UNPOISON(addr, size) ASAN_UNPOISON_MEMORY_REGION((addr), (size))
#else
    #define VPX_ASAN_POISON(addr, size)   ((void)0)
    #define VPX_ASAN_UNPOISON(addr, size) ((void)0)
#endif
