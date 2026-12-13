cmake_minimum_required(VERSION 3.25)
project(VanPrismX VERSION 0.1.0 LANGUAGES CXX C)

# ============================================================
# C++23 Standard & Global Build Settings
# ============================================================
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO ON)

option(VPX_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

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
    SYSTEM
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
set(KTX_FEATURE_STATIC_LIBRARY ON CACHE BOOL "" FORCE)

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
    GIT_TAG        v1.3
)
FetchContent_MakeAvailable(meshoptimizer)
target_compile_options(meshoptimizer PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-mavx2 -mfma -fno-math-errno -fno-trapping-math>
    $<$<CXX_COMPILER_ID:MSVC>:/arch:AVX2 /fp:except->
)


# 6. Tracy Profiler
option(VPX_ENABLE_PROFILING "Enable Tracy Profiler" ON)

if(VPX_ENABLE_PROFILING)
    FetchContent_Declare(
        tracy
        GIT_REPOSITORY https://github.com/wolfpld/tracy.git
        GIT_TAG        v0.14.0
        SYSTEM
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
    SYSTEM
)
FetchContent_MakeAvailable(fastgltf)
target_compile_options(fastgltf PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-mavx2 -mfma -fno-math-errno -fno-trapping-math>
    $<$<CXX_COMPILER_ID:MSVC>:/arch:AVX2 /fp:except->
)

# 9. GLM (Header-Only Math Library)
set(GLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLM_BUILD_LIBRARY OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    glm
    GIT_REPOSITORY https://github.com/g-truc/glm.git
    GIT_TAG        1.0.3
    SYSTEM
)
FetchContent_MakeAvailable(glm)

# 10. enkiTS (Lightweight C++ Work-Stealing Task Scheduler)
set(ENKITS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(ENKITS_BUILD_C_INTERFACE OFF CACHE BOOL "" FORCE)
set(ENKITS_INSTALL OFF CACHE BOOL "" FORCE)
set(ENKITS_BUILD_SHARED OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    enkiTS
    GIT_REPOSITORY https://github.com/dougbinks/enkiTS.git
    GIT_TAG        v1.12
    SYSTEM
)
FetchContent_MakeAvailable(enkiTS)
target_compile_options(enkiTS PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-fno-exceptions -fno-rtti>
    $<$<CXX_COMPILER_ID:MSVC>:/EHs-c- /GR->
)

# ============================================================
# Slang Shader Compiler Target & SPIR-V Validation Target
# ============================================================
find_program(SLANG_COMPILER slangc
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
    REQUIRED
)
find_program(SPIRV_VAL spirv-val
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
    REQUIRED
)

set(SHADER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders")
set(SHADER_BIN_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY ${SHADER_BIN_DIR})

set(SHADER_COMMON_FILES
    "${SHADER_SRC_DIR}/common/gpu_types.slang"
    "${SHADER_SRC_DIR}/common/bindless.slang"
    "${SHADER_SRC_DIR}/common/barycentrics.slang"
    "${SHADER_SRC_DIR}/common/pbr.slang"
    "${SHADER_SRC_DIR}/common/ibl.slang"
    "${SHADER_SRC_DIR}/common/tonemap.slang"
)

function(vpx_add_slang_shader SOURCE_FILE STAGE OUTPUT_FILE)
    set(SLANG_DEPFILE "${SHADER_BIN_DIR}/${OUTPUT_FILE}.d")
    set(DEPFILE_ARG "")
    if(CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
        set(DEPFILE_ARG DEPFILE "${SLANG_DEPFILE}")
    endif()
    add_custom_command(
        OUTPUT "${SHADER_BIN_DIR}/${OUTPUT_FILE}"
        COMMAND ${SLANG_COMPILER} "${SHADER_SRC_DIR}/${SOURCE_FILE}"
                -I "${SHADER_SRC_DIR}"
                -stage ${STAGE}
                -target spirv
                -profile spirv_1_6
                -capability spvGroupNonUniform+spvGroupNonUniformBallot+spvGroupNonUniformShuffle
                -fvk-use-scalar-layout
                -warnings-as-errors all
                -Wno-41012
                -depfile "${SLANG_DEPFILE}"
                -entry main
                -o "${SHADER_BIN_DIR}/${OUTPUT_FILE}"
        COMMAND ${SPIRV_VAL}
                --target-env vulkan1.3
                --scalar-block-layout
                "${SHADER_BIN_DIR}/${OUTPUT_FILE}"
        DEPENDS "${SHADER_SRC_DIR}/${SOURCE_FILE}" ${SHADER_COMMON_FILES}
        ${DEPFILE_ARG}
        COMMENT "Compiling & Validating Slang Shader (${STAGE}): ${SOURCE_FILE}"
        VERBATIM
    )
endfunction()

vpx_add_slang_shader("meshlet.task.slang"           amplification "meshlet.task.spv")
vpx_add_slang_shader("meshlet.mesh.slang"           mesh          "meshlet.mesh.spv")
vpx_add_slang_shader("meshlet.frag.slang"           fragment      "meshlet.frag.spv")
vpx_add_slang_shader("meshlet_mask.mesh.slang"      mesh          "meshlet_mask.mesh.spv")
vpx_add_slang_shader("meshlet_mask.frag.slang"      fragment      "meshlet_mask.frag.spv")
vpx_add_slang_shader("visbuffer_resolve.comp.slang" compute       "visbuffer_resolve.comp.spv")
vpx_add_slang_shader("dfg_lut.comp.slang"           compute       "dfg_lut.comp.spv")
vpx_add_slang_shader("fullscreen.mesh.slang"        mesh          "fullscreen.mesh.spv")
vpx_add_slang_shader("tonemap.frag.slang"           fragment      "tonemap.frag.spv")

add_custom_target(vpx_shaders ALL
    DEPENDS
        "${SHADER_BIN_DIR}/meshlet.task.spv"
        "${SHADER_BIN_DIR}/meshlet.mesh.spv"
        "${SHADER_BIN_DIR}/meshlet.frag.spv"
        "${SHADER_BIN_DIR}/meshlet_mask.mesh.spv"
        "${SHADER_BIN_DIR}/meshlet_mask.frag.spv"
        "${SHADER_BIN_DIR}/visbuffer_resolve.comp.spv"
        "${SHADER_BIN_DIR}/dfg_lut.comp.spv"
        "${SHADER_BIN_DIR}/fullscreen.mesh.spv"
        "${SHADER_BIN_DIR}/tonemap.frag.spv"
)

# ============================================================
# Project Targets
# ============================================================

# 1. Core Module (Platform, Logging, Memory, Math, Compiler Flags)
add_library(vpx_core STATIC
    src/core/logging.cpp
    src/core/platform/window.cpp
    src/core/threading/job_system.cpp
)
target_include_directories(vpx_core PUBLIC
    src
    include
)
target_compile_options(vpx_core PUBLIC
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:
        -fno-exceptions
        -fno-rtti
        -fno-math-errno
        -fno-trapping-math
        -mavx2
        -mfma
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        -Wno-unused-parameter
        -Wno-missing-field-initializers
        $<$<BOOL:${VPX_WARNINGS_AS_ERRORS}>:-Werror>
    >
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:
        /EHs-c-
        /GR-
        /Zc:preprocessor
        /utf-8
        /arch:AVX2
        /W4
        $<$<BOOL:${VPX_WARNINGS_AS_ERRORS}>:/WX>
    >
)
target_compile_definitions(vpx_core PUBLIC
    GLFW_INCLUDE_NONE
    $<$<PLATFORM_ID:Windows>:WIN32_LEAN_AND_MEAN NOMINMAX>
    $<$<CXX_COMPILER_ID:MSVC>:_HAS_EXCEPTIONS=0>
)
target_link_libraries(vpx_core
    PUBLIC
        glfw
        Vulkan::Headers
        glm::glm-header-only
        $<$<BOOL:${VPX_ENABLE_PROFILING}>:Tracy::TracyClient>
    PRIVATE
        enkiTS
)


# 2. RHI Module (Vulkan Backend)
add_library(vpx_rhi STATIC
    src/rhi/vulkan/context.cpp
    src/rhi/vulkan/validation.cpp
    src/rhi/vulkan/swapchain.cpp
    src/rhi/vulkan/frame_data.cpp
    src/rhi/vulkan/transfer_manager.cpp
    src/rhi/vulkan/transfer_manager_images.cpp
    src/rhi/pipeline/pipeline.cpp
    src/rhi/pipeline/compute_pipeline.cpp
    src/rhi/pipeline/bindless_heap.cpp
    src/rhi/resources/buffer.cpp
    src/rhi/resources/image.cpp
    src/rhi/resources/sampler.cpp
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
set(VPX_IMGUI_THIRD_PARTY_SOURCES
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
)
set_source_files_properties(${VPX_IMGUI_THIRD_PARTY_SOURCES} PROPERTIES
    COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang>:-w>;$<$<CXX_COMPILER_ID:MSVC>:/w>"
)

add_library(vpx_ui STATIC
    src/ui/imgui_layer.cpp
    ${VPX_IMGUI_THIRD_PARTY_SOURCES}
)
target_include_directories(vpx_ui SYSTEM PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)
target_include_directories(vpx_ui PUBLIC src include)
target_link_libraries(vpx_ui PUBLIC vpx_rhi vpx_core glfw Vulkan::Headers volk)

target_compile_definitions(vpx_ui PUBLIC
    IMGUI_IMPL_VULKAN_NO_PROTOTYPES
    VPX_IMGUI_DIR="${imgui_SOURCE_DIR}"
)

# 4. Assets Module
set_source_files_properties(src/assets/textures/stb_image_impl.cpp PROPERTIES
    COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang>:-w>;$<$<CXX_COMPILER_ID:MSVC>:/w>"
)
add_library(vpx_assets STATIC
    src/assets/loaders/gltf_loader.cpp
    src/assets/textures/stb_image_impl.cpp
    src/assets/textures/texture_loader.cpp
)
target_include_directories(vpx_assets SYSTEM PRIVATE third_party/stb)
target_include_directories(vpx_assets PUBLIC src include)
target_link_libraries(vpx_assets PUBLIC vpx_core fastgltf ktx)

# 5. Renderer Module
add_library(vpx_renderer STATIC
    src/renderer/renderer.cpp
    src/renderer/scene/meshlet.cpp
    src/renderer/scene/camera.cpp
    src/renderer/scene/meshlet_model.cpp
    src/renderer/scene/meshlet_model_materials.cpp
    src/renderer/scene/meshlet_culler.cpp
    src/renderer/targets/visibility_buffer.cpp
    src/renderer/targets/hdr_color_buffer.cpp
    src/renderer/passes/resolve_pass.cpp
    src/renderer/passes/dfg_lut_generator.cpp
    src/renderer/passes/visibility_pass.cpp
    src/renderer/passes/tonemap_pass.cpp
    src/renderer/passes/ui_pass.cpp
)
target_include_directories(vpx_renderer PUBLIC src include)
target_link_libraries(vpx_renderer PUBLIC vpx_rhi vpx_core vpx_ui vpx_assets)

add_dependencies(vpx_renderer vpx_shaders)
target_compile_definitions(vpx_renderer PUBLIC
    VPX_SHADER_DIR="${SHADER_BIN_DIR}"
)

# 6. Main Executable Target
add_executable(VanPrismX
    src/app/main.cpp
    src/app/cli_options.cpp
)
target_link_libraries(VanPrismX PRIVATE vpx_renderer vpx_ui vpx_rhi vpx_core)

# 7. Optional External Asset Fetcher Target
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
    add_custom_target(fetch_assets
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tools/fetch_assets.py"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        COMMENT "Fetching external VanPrismX test scenes (manifest.json)..."
        USES_TERMINAL
    )
endif()
