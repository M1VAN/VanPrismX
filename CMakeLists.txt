cmake_minimum_required(VERSION 3.25)
project(VanPrismX VERSION 0.1.0 LANGUAGES CXX C)

# ============================================================
# C++20 Standard & Compiler Settings
# ============================================================
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Disable Exceptions & RTTI project-wide
add_compile_options(
    $<$<CXX_COMPILER_ID:GNU,Clang>:-fno-exceptions -fno-rtti -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-unused-parameter>
    $<$<CXX_COMPILER_ID:MSVC>:/EHs-c- /GR- /W4 /permissive->
)

# ============================================================
# Vulkan SDK
# ============================================================

find_package(Vulkan REQUIRED)

if(Vulkan_FOUND)
    include_directories(${Vulkan_INCLUDE_DIRS})
    link_directories(${Vulkan_LIBRARY_DIRS})
endif()

# ============================================================
# Fetch External Dependencies
# ============================================================

include(FetchContent)

# 1. Vulkan Memory Allocator (VMA)
FetchContent_Declare(
    VulkanMemoryAllocator
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
    GIT_TAG        v3.4.0
)
FetchContent_MakeAvailable(VulkanMemoryAllocator)

# 2. GLFW (Windowing)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG        3.4
)
FetchContent_MakeAvailable(glfw)

# 3. KTX2 (Texture Loading)
set(KTX_FEATURE_TESTS OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_DOCS OFF CACHE BOOL "" FORCE)
set(KTX_FEATURE_TOOLS OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    ktx
    GIT_REPOSITORY https://github.com/KhronosGroup/KTX-Software.git
    GIT_TAG        v4.4.2
)
FetchContent_MakeAvailable(ktx)

# ============================================================
# Project Targets
# ============================================================

# 1. Core Module (Platform, Logging, Memory, Math)
add_library(vpx_core STATIC
    src/core/logging.cpp
    src/core/platform/window.cpp
)
target_include_directories(vpx_core PUBLIC
    src
    include
)
target_link_libraries(vpx_core PUBLIC glfw)

# 2. RHI Module (Vulkan Backend) (Render Hardware Interface)
add_library(vpx_rhi STATIC
    src/rhi/vulkan/context.cpp
)
target_include_directories(vpx_rhi PUBLIC src include)
target_link_libraries(vpx_rhi PUBLIC vpx_core Vulkan::Vulkan GPUOpen::VulkanMemoryAllocator)

# 3. Main Executable Target
add_executable(VanPrismX src/app/main.cpp)
target_link_libraries(VanPrismX PRIVATE vpx_rhi vpx_core)
