# ============================================================
# Project Targets
# ============================================================

# 1. Core Module (Platform, Logging, Memory, Math, Compiler Flags)
add_library(vpx_core STATIC
    core/logging.cpp
    core/platform/window.cpp
    core/threading/job_system.cpp
)
target_include_directories(vpx_core PUBLIC
    "${PROJECT_SOURCE_DIR}/src"
    "${PROJECT_SOURCE_DIR}/include"
)
target_link_libraries(vpx_core
    PUBLIC
        vpx_compiler_options
        vpx_sanitizers
        Vulkan::Headers
        glm::glm-header-only
        $<$<BOOL:${VPX_ENABLE_PROFILING}>:Tracy::TracyClient>
    PRIVATE
        glfw
        enkiTS
)

# 2. RHI Module (Vulkan Backend)
add_library(vpx_rhi STATIC
    rhi/vulkan/vma_impl.cpp
    rhi/vulkan/context.cpp
    rhi/vulkan/physical_device_selector.cpp
    rhi/vulkan/immediate_submit.cpp
    rhi/vulkan/image_upload_utils.cpp
    rhi/vulkan/validation.cpp
    rhi/vulkan/swapchain.cpp
    rhi/vulkan/frame_data.cpp
    rhi/vulkan/transfer_manager.cpp
    rhi/vulkan/transfer_manager_images.cpp
    rhi/pipeline/shader_module.cpp
    rhi/pipeline/pipeline.cpp
    rhi/pipeline/compute_pipeline.cpp
    rhi/pipeline/bindless_slot_allocator.cpp
    rhi/pipeline/bindless_heap.cpp
    rhi/resources/buffer.cpp
    rhi/resources/acceleration_structure.cpp
    rhi/resources/image.cpp
    rhi/resources/sampler.cpp
)
target_include_directories(vpx_rhi PUBLIC
    "${PROJECT_SOURCE_DIR}/src"
    "${PROJECT_SOURCE_DIR}/include"
)
target_compile_definitions(vpx_rhi PUBLIC VK_NO_PROTOTYPES)
target_link_libraries(vpx_rhi PUBLIC
    vpx_core
    Vulkan::Headers
    GPUOpen::VulkanMemoryAllocator
    volk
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
    ui/imgui_layer.cpp
    ${VPX_IMGUI_THIRD_PARTY_SOURCES}
)
target_include_directories(vpx_ui SYSTEM PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)
target_include_directories(vpx_ui PUBLIC
    "${PROJECT_SOURCE_DIR}/src"
    "${PROJECT_SOURCE_DIR}/include"
)
target_link_libraries(vpx_ui
    PUBLIC
        vpx_rhi
        vpx_core
        Vulkan::Headers
        volk
    PRIVATE
        glfw
)
target_compile_definitions(vpx_ui PUBLIC
    IMGUI_IMPL_VULKAN_NO_PROTOTYPES
    VPX_IMGUI_DIR="${imgui_SOURCE_DIR}"
)

# 4. Assets Module
set(VPX_ASSETS_THIRD_PARTY_SOURCES
    assets/textures/stb_image_impl.cpp
    assets/textures/tinyexr_impl.cpp
    ${tinyexr_SOURCE_DIR}/deps/miniz/miniz.c
)
set_source_files_properties(${VPX_ASSETS_THIRD_PARTY_SOURCES} PROPERTIES
    COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang>:-w>;$<$<C_COMPILER_ID:GNU,Clang>:-w>;$<$<CXX_COMPILER_ID:MSVC>:/w>;$<$<C_COMPILER_ID:MSVC>:/w>"
)
add_library(vpx_assets STATIC
    assets/loaders/gltf_loader.cpp
    ${VPX_ASSETS_THIRD_PARTY_SOURCES}
    assets/textures/texture_loader.cpp
    assets/textures/hdri_loader.cpp
)
target_include_directories(vpx_assets SYSTEM PRIVATE
    "${PROJECT_SOURCE_DIR}/third_party/stb"
    "${tinyexr_SOURCE_DIR}"
    "${tinyexr_SOURCE_DIR}/deps/miniz"
)
target_include_directories(vpx_assets PUBLIC
    "${PROJECT_SOURCE_DIR}/src"
    "${PROJECT_SOURCE_DIR}/include"
)
find_package(Threads REQUIRED)
target_link_libraries(vpx_assets PUBLIC vpx_core fastgltf ktx PRIVATE Threads::Threads)

# 5. Renderer Module
add_library(vpx_renderer STATIC
    renderer/renderer.cpp
    renderer/scene/meshlet.cpp
    renderer/scene/camera.cpp
    renderer/scene/acceleration_structure_manager.cpp
    renderer/scene/async_model_streamer.cpp
    renderer/scene/hiz_history_state.cpp
    renderer/scene/meshlet_scene_baker.cpp
    renderer/scene/meshlet_model.cpp
    renderer/scene/meshlet_model_materials.cpp
    renderer/scene/meshlet_culler.cpp
    renderer/targets/viewport_targets.cpp
    renderer/targets/visibility_buffer.cpp
    renderer/targets/hdr_color_buffer.cpp
    renderer/targets/hiz_pyramid.cpp
    renderer/targets/shadow_mask_buffer.cpp
    renderer/passes/resolve_pass.cpp
    renderer/passes/shadow_ray_pass.cpp
    renderer/passes/restir_di_pass.cpp
    renderer/passes/rtgi_pass.cpp
    renderer/passes/dfg_lut_generator.cpp
    renderer/passes/hdri_cubemap_generator.cpp
    renderer/passes/visibility_pass.cpp
    renderer/passes/hiz_pass.cpp
    renderer/passes/tonemap_pass.cpp
    renderer/passes/ui_pass.cpp
)
target_include_directories(vpx_renderer PUBLIC
    "${PROJECT_SOURCE_DIR}/src"
    "${PROJECT_SOURCE_DIR}/include"
)
target_link_libraries(vpx_renderer
    PUBLIC
        vpx_rhi
        vpx_core
        vpx_assets
    PRIVATE
        meshoptimizer
)

add_dependencies(vpx_renderer vpx_shaders)
target_compile_definitions(vpx_renderer PUBLIC
    VPX_SHADER_DIR="${SHADER_BIN_DIR}"
)

# 6. Main Executable Target
add_executable(VanPrismX
    app/main.cpp
    app/cli_options.cpp
)
target_link_libraries(VanPrismX PRIVATE vpx_renderer vpx_ui vpx_rhi vpx_core)

# Keep single-config (Ninja/Makefiles) binary at ${PROJECT_BINARY_DIR}/VanPrismX to match CI
set_target_properties(VanPrismX PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
)
vpx_deploy_msvc_asan_runtime(VanPrismX)
