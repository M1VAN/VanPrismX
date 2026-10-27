cmake_minimum_required(VERSION 3.25)
project(VanPrismX VERSION 0.1.0 LANGUAGES CXX C)

# ============================================================
# C++23 Standard & Global Build Settings
# ============================================================
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ============================================================
# Vulkan SDK
# ============================================================
find_package(Vulkan REQUIRED)

# ============================================================
# Fetch External Dependencies
# (Fetched BEFORE project warning flags so 3rd-party targets aren't polluted)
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

# 8. fastgltf (SIMD-accelerated C++20 glTF 2.0 Loader)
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

# Compile meshlet.task.slang -> meshlet.task.spv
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
            -fvk-use-scalar-layout
            -entry main
            -o "${SHADER_BIN_DIR}/meshlet.mesh.spv"
    DEPENDS "${SHADER_SRC_DIR}/meshlet.mesh.slang"
    COMMENT "Compiling Slang Mesh Shader: meshlet.mesh.slang"
)

# Compile meshlet.frag.slang -> meshlet.frag.spv
add_custom_command(
    OUTPUT "${SHADER_BIN_DIR}/meshlet.frag.spv"
    COMMAND ${SLANG_COMPILER} "${SHADER_SRC_DIR}/meshlet.frag.slang"
            -stage fragment
            -target spirv
            -fvk-use-scalar-layout
            -entry main
            -o "${SHADER_BIN_DIR}/meshlet.frag.spv"
    DEPENDS "${SHADER_SRC_DIR}/meshlet.frag.slang"
    COMMENT "Compiling Slang Fragment Shader: meshlet.frag.slang"
)

# Compile visbuffer_resolve.comp.slang -> visbuffer_resolve.comp.spv
add_custom_command(
    OUTPUT "${SHADER_BIN_DIR}/visbuffer_resolve.comp.spv"
    COMMAND ${SLANG_COMPILER} "${SHADER_SRC_DIR}/visbuffer_resolve.comp.slang"
            -stage compute
            -target spirv
            -fvk-use-scalar-layout
            -entry main
            -o "${SHADER_BIN_DIR}/visbuffer_resolve.comp.spv"
    DEPENDS "${SHADER_SRC_DIR}/visbuffer_resolve.comp.slang"
    COMMENT "Compiling Slang Compute Shader: visbuffer_resolve.comp.slang"
)

add_custom_target(vpx_shaders ALL
    DEPENDS
        "${SHADER_BIN_DIR}/meshlet.task.spv"
        "${SHADER_BIN_DIR}/meshlet.mesh.spv"
        "${SHADER_BIN_DIR}/meshlet.frag.spv"
        "${SHADER_BIN_DIR}/visbuffer_resolve.comp.spv"
)

# ============================================================
# Project Targets
# ============================================================

# 1. Core Module (Platform, Logging, Memory, Math, Compiler Flags)
add_library(vpx_core STATIC
    src/core/logging.cpp
    src/core/platform/window.cpp
)
target_include_directories(vpx_core PUBLIC
    src
    include
)
target_compile_options(vpx_core PUBLIC
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:
        -fno-exceptions
        -fno-rtti
        -mavx2
        -mfma
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        -Wno-unused-parameter
    >
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:
        /EHs-c-
        /GR-
        /arch:AVX2
        /W4
    >
)
target_link_libraries(vpx_core PUBLIC glfw)

if(VPX_ENABLE_PROFILING)
    target_link_libraries(vpx_core PUBLIC Tracy::TracyClient)
    target_compile_definitions(vpx_core PUBLIC TRACY_ENABLE)
endif()

# 2. RHI Module (Vulkan Backend)
add_library(vpx_rhi STATIC
    src/rhi/vulkan/context.cpp
    src/rhi/vulkan/swapchain.cpp
    src/rhi/vulkan/frame_data.cpp
    src/rhi/pipeline/pipeline.cpp
    src/rhi/pipeline/compute_pipeline.cpp
    src/rhi/resources/buffer.cpp
)
target_include_directories(vpx_rhi PUBLIC src include)
target_compile_definitions(vpx_rhi PUBLIC VK_NO_PROTOTYPES)
target_link_libraries(vpx_rhi PUBLIC
    vpx_core
    Vulkan::Headers
    GPUOpen::VulkanMemoryAllocator
    volk
    meshoptimizer
)

# 3. UI Module Target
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
target_include_directories(vpx_ui SYSTEM PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)
target_include_directories(vpx_ui PUBLIC src include)
target_link_libraries(vpx_ui PUBLIC vpx_rhi vpx_core glfw Vulkan::Headers volk)

target_compile_definitions(vpx_ui PUBLIC
    VK_VERSION_1_3
    IMGUI_IMPL_VULKAN_HAS_DYNAMIC_RENDERING
    IMGUI_IMPL_VULKAN_NO_PROTOTYPES
    VPX_IMGUI_DIR="${imgui_SOURCE_DIR}"
)

# 4. Assets Module
add_library(vpx_assets STATIC
    src/assets/loaders/gltf_loader.cpp
)
target_include_directories(vpx_assets PUBLIC src include)
target_link_libraries(vpx_assets PUBLIC vpx_core fastgltf ktx)

# 5. Renderer Module
add_library(vpx_renderer STATIC
    src/renderer/renderer.cpp
    src/renderer/scene/meshlet.cpp
    src/renderer/scene/camera.cpp
    src/renderer/scene/meshlet_model.cpp
    src/renderer/targets/visibility_buffer.cpp
    src/renderer/targets/hdr_color_buffer.cpp
    src/renderer/passes/resolve_pass.cpp
    src/renderer/passes/visibility_pass.cpp
    src/renderer/passes/blit_pass.cpp
    src/renderer/passes/ui_pass.cpp
)
target_include_directories(vpx_renderer PUBLIC src include)
target_link_libraries(vpx_renderer PUBLIC vpx_rhi vpx_core vpx_ui vpx_assets)

add_dependencies(vpx_renderer vpx_shaders)
target_compile_definitions(vpx_renderer PUBLIC
    VPX_SHADER_DIR="${SHADER_BIN_DIR}"
)

# 6. Main Executable Target
add_executable(VanPrismX src/app/main.cpp)
target_link_libraries(VanPrismX PRIVATE vpx_renderer vpx_ui vpx_rhi vpx_core)
