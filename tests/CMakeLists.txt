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
    # cli_options.cpp is compiled directly into VanPrismX in src/CMakeLists.txt
    "${PROJECT_SOURCE_DIR}/src/app/cli_options.cpp"
)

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
