cmake_minimum_required(VERSION 3.25)
project(VanPrismX VERSION 0.1.0 LANGUAGES CXX C)

# ============================================================
# C++20 Standard & Compiler Settings
# ============================================================
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Disable Exceptions & RTTI project-wide
add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>
    $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
    $<$<COMPILE_LANGUAGE:CXX>:-Wshadow>
    #$<$<COMPILE_LANGUAGE:CXX>:-Wconversion> doesn't work with ktx
    $<$<COMPILE_LANGUAGE:CXX>:-Wno-unused-parameter>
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

# 4. Volk (Vulkan Meta-Loader)
FetchContent_Declare(
    volk
    GIT_REPOSITORY https://github.com/zeux/volk.git
    GIT_TAG        vulkan-sdk-1.4.350.0
)
FetchContent_MakeAvailable(volk)

# 5. meshoptimizer (Meshlet generation, cluster bounds & LODs)
FetchContent_Declare(
    meshoptimizer
    GIT_REPOSITORY https://github.com/zeux/meshoptimizer.git
    GIT_TAG        v1.2
)
FetchContent_MakeAvailable(meshoptimizer)

# 6. Tracy Profiler
option(VPX_ENABLE_PROFILING "Enable Tracy Profiler" ON)

if(VPX_ENABLE_PROFILING)
    FetchContent_Declare(
        tracy
        GIT_REPOSITORY https://github.com/wolfpld/tracy.git
        GIT_TAG        v0.14.0
    )
    set(TRACY_ENABLE ON CACHE BOOL "" FORCE)
    set(TRACY_ON_DEMAND ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(tracy)
endif()

# 7. Dear ImGui (Docking Branch)
FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG        v1.92.9b-docking
)
FetchContent_MakeAvailable(imgui)

# Fastgltf (SIMD-accelerated C++20 glTF 2.0 Loader)
set(FASTGLTF_ENABLE_DEPRECATED_WARNINGS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    fastgltf
    GIT_REPOSITORY https://github.com/spnda/fastgltf.git
    GIT_TAG        v0.9.0
)
FetchContent_MakeAvailable(fastgltf)

# ============================================================
# Slang Shader Compiler Target
# ============================================================
find_program(SLANG_COMPILER slangc REQUIRED)

set(SHADER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders")
set(SHADER_BIN_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY ${SHADER_BIN_DIR})

# Compile meshlet.task.slang -> meshlet.tasl.spv
add_custom_command(
    OUTPUT "${SHADER_BIN_DIR}/meshlet.task.spv"
    COMMAND ${SLANG_COMPILER} "${SHADER_SRC_DIR}/meshlet.task.slang"
            -stage amplification
            -target spirv
            -fvk-use-scalar-layout
            -entry main
            -o "${SHADER_BIN_DIR}/meshlet.task.spv"
    DEPENDS "${SHADER_SRC_DIR}/meshlet.task.slang"
    COMMENT "Compiling Slang Task Shader: meshlet.task.slang"
)

# Compile meshlet.mesh.slang -> meshlet.mesh.spv
add_custom_command(
    OUTPUT "${SHADER_BIN_DIR}/meshlet.mesh.spv"
    COMMAND ${SLANG_COMPILER} "${SHADER_SRC_DIR}/meshlet.mesh.slang"
            -stage mesh
            -target spirv
            -fvk-use-scalar-layout # Generates scalar SPIR-V layout
            -entry main
            -o "${SHADER_BIN_DIR}/meshlet.mesh.spv"
    DEPENDS "${SHADER_SRC_DIR}/meshlet.mesh.slang"
    COMMENT "Compiling Slang Fragment Shader: meshlet.mesh.slang"
)

# Compile meshlet.frag.slang -> meshlet.frag.spv
add_custom_command(
    OUTPUT "${SHADER_BIN_DIR}/meshlet.frag.spv"
    COMMAND ${SLANG_COMPILER} "${SHADER_SRC_DIR}/meshlet.frag.slang"
            -stage fragment
            -target spirv
            -entry main
            -o "${SHADER_BIN_DIR}/meshlet.frag.spv"
    DEPENDS "${SHADER_SRC_DIR}/meshlet.frag.slang"
    COMMENT "Compiling Slang Fragment Shader: meshlet.frag.slang"
)

add_custom_target(vpx_shaders ALL
    DEPENDS
        "${SHADER_BIN_DIR}/meshlet.task.spv"
        "${SHADER_BIN_DIR}/meshlet.mesh.spv"
        "${SHADER_BIN_DIR}/meshlet.frag.spv"
)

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

if(VPX_ENABLE_PROFILING)
    target_link_libraries(vpx_core PUBLIC Tracy::TracyClient)
    target_compile_definitions(vpx_core PUBLIC TRACY_ENABLE)
endif()

# 2. RHI Module (Vulkan Backend) (Render Hardware Interface)
add_library(vpx_rhi STATIC
    src/rhi/vulkan/context.cpp
    src/rhi/vulkan/swapchain.cpp
    src/rhi/vulkan/frame_data.cpp
    src/rhi/pipeline/pipeline.cpp
    src/rhi/resources/buffer.cpp
)
target_include_directories(vpx_rhi PUBLIC src include)
target_link_libraries(vpx_rhi PUBLIC
    vpx_core
    Vulkan::Vulkan
    GPUOpen::VulkanMemoryAllocator
    volk
    meshoptimizer
)

# UI Module Target
add_library(vpx_ui STATIC
    src/ui/imgui_layer.cpp
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
)
target_include_directories(vpx_ui PUBLIC
    src
    include
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)
target_link_libraries(vpx_ui PUBLIC vpx_rhi vpx_core glfw Vulkan::Vulkan volk)

target_compile_definitions(vpx_ui PUBLIC
    VK_VERSION_1_3
    IMGUI_IMPL_VULKAN_HAS_DYNAMIC_RENDERING
    IMGUI_IMPL_VULKAN_NO_PROTOTYPES
    VPX_IMGUI_DIR="${imgui_SOURCE_DIR}"
)

# Assets Module
add_library(vpx_assets STATIC
    src/assets/loaders/gltf_loader.cpp
)
target_include_directories(vpx_assets PUBLIC src include)
target_link_libraries(vpx_assets PUBLIC vpx_core fastgltf)

# Renderer Module
add_library(vpx_renderer STATIC
    src/renderer/renderer.cpp
    src/renderer/scene/meshlet.cpp
    src/renderer/scene/camera.cpp
)
target_include_directories(vpx_renderer PUBLIC src include)
target_link_libraries(vpx_renderer PUBLIC vpx_rhi vpx_core vpx_ui vpx_assets)

# Ensure shaders compile before renderer builds & expose shader path
add_dependencies(vpx_renderer vpx_shaders)
target_compile_definitions(vpx_renderer PUBLIC
    VPX_SHADER_DIR="${SHADER_BIN_DIR}"
)

# 3. Main Executable Target
add_executable(VanPrismX src/app/main.cpp)
target_link_libraries(VanPrismX PRIVATE vpx_renderer vpx_ui vpx_rhi vpx_core)
