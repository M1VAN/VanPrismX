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

set(SHADER_SRC_DIR "${PROJECT_SOURCE_DIR}/src/shaders")
set(SHADER_BIN_DIR "${PROJECT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_BIN_DIR}")

set(SHADER_COMMON_FILES
    "${SHADER_SRC_DIR}/common/gpu_types.slang"
    "${SHADER_SRC_DIR}/common/bindless.slang"
    "${SHADER_SRC_DIR}/common/barycentrics.slang"
    "${SHADER_SRC_DIR}/common/pbr.slang"
    "${SHADER_SRC_DIR}/common/ibl.slang"
    "${SHADER_SRC_DIR}/common/tonemap.slang"
)

if(NOT VPX_SANITIZER STREQUAL "OFF")
    set(VPX_SLANG_DEBUG_FLAGS -g2 -DVPX_SHADER_DEBUG=1)
else()
    set(VPX_SLANG_DEBUG_FLAGS
        "-g$<IF:$<CONFIG:Debug>,2,0>"
        "-DVPX_SHADER_DEBUG=$<IF:$<CONFIG:Debug>,1,0>"
    )
endif()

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
                ${VPX_SLANG_DEBUG_FLAGS}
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
