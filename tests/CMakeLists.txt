# --- Tier 0: Pure CPU Unit Tests (label: unit, < 1 s, zero GPU / zero GLFW) ---
add_executable(vpx_unit_tests
    unit/test_ring_allocator.cpp
    unit/test_job_system.cpp
    unit/test_logging.cpp
    unit/test_camera.cpp
    unit/test_meshlet.cpp
    unit/test_hiz_math.cpp
    unit/test_abi_layout.cpp
    unit/test_cli_options.cpp
    unit/test_bindless_slot_allocator.cpp
    unit/test_rt_math.cpp
    unit/test_hdri_zpp.cpp
    unit/test_restir_math.cpp
    unit/test_hash_grid_math.cpp
    # cli_options.cpp is compiled directly into VanPrismX in src/CMakeLists.txt
    "${PROJECT_SOURCE_DIR}/src/app/cli_options.cpp"
)

add_dependencies(vpx_unit_tests vpx_test_shaders)

target_link_libraries(vpx_unit_tests PRIVATE
    vpx_renderer
    vpx_assets
    vpx_core
    GTest::gtest_main
)

# Keep binary in ${PROJECT_BINARY_DIR}/tests and deploy MSVC ASan runtime DLL if active
set_target_properties(vpx_unit_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/tests"
)
vpx_deploy_msvc_asan_runtime(vpx_unit_tests)

# Single-process invocation avoids repeating Tracy/runtime startup across 34 processes
add_test(NAME vpx_unit_tests COMMAND vpx_unit_tests)
set_tests_properties(vpx_unit_tests PROPERTIES LABELS "unit")

# --- Layer B: Slang Reflection JSON ABI Parity Check (label: unit) ---
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND)
    add_test(
        NAME vpx_slang_abi_check
        COMMAND ${Python3_EXECUTABLE} "${PROJECT_SOURCE_DIR}/tools/check_slang_abi.py"
                "${VPX_ABI_REFLECT_JSON}"
    )
    set_tests_properties(vpx_slang_abi_check PROPERTIES LABELS "unit")
endif()

# --- Tier 1: Headless Vulkan GPU & Slang Compute Math Tests (labels: gpu, gpu-av) ---
add_executable(vpx_gpu_tests
    gpu/gpu_test_main.cpp
    gpu/test_rhi_lifecycle.cpp
    gpu/test_dfg_lut.cpp
    gpu/test_visibility_pass.cpp
    gpu/test_hiz_pass.cpp
    gpu/test_resolve_pass.cpp
    gpu/test_shader_math.cpp
    gpu/test_ray_tracing.cpp
    gpu/test_shadow_pass.cpp
)

add_dependencies(vpx_gpu_tests vpx_shaders vpx_test_shaders)

target_include_directories(vpx_gpu_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/gpu")
target_compile_definitions(vpx_gpu_tests PRIVATE
    VPX_TEST_SHADER_DIR="${TEST_SHADER_BIN_DIR}"
)

target_link_libraries(vpx_gpu_tests PRIVATE
    vpx_renderer
    vpx_rhi
    vpx_core
    GTest::gtest
)

set_target_properties(vpx_gpu_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/tests"
)
vpx_deploy_msvc_asan_runtime(vpx_gpu_tests)

# Single-process registration so one headless VkDevice serves the entire suite
add_test(NAME vpx_gpu_tests COMMAND vpx_gpu_tests)
set_tests_properties(vpx_gpu_tests PROPERTIES LABELS "gpu")

add_test(NAME vpx_gpu_tests_gpuav COMMAND vpx_gpu_tests --gpu-av)
set_tests_properties(vpx_gpu_tests_gpuav PROPERTIES LABELS "gpu-av")
