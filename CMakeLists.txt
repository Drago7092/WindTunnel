cmake_minimum_required(VERSION 3.24)
project(WindTunnel VERSION 1.0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(WINDTUNNEL_BUILD_TESTS "Build C++20 unit tests" ON)
option(WINDTUNNEL_STATIC_RUNTIME "Statically link the MSVC C/C++ runtime for standalone releases" OFF)

if(MSVC AND WINDTUNNEL_STATIC_RUNTIME)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    set(USE_MSVC_RUNTIME_LIBRARY_DLL OFF CACHE BOOL "" FORCE)
endif()

find_package(Vulkan REQUIRED)

if(TARGET Vulkan::glslc)
    set(GLSLC_EXECUTABLE $<TARGET_FILE:Vulkan::glslc>)
elseif(DEFINED Vulkan_GLSLC_EXECUTABLE AND EXISTS "${Vulkan_GLSLC_EXECUTABLE}")
    set(GLSLC_EXECUTABLE "${Vulkan_GLSLC_EXECUTABLE}")
elseif(DEFINED ENV{VULKAN_SDK})
    find_program(GLSLC_EXECUTABLE NAMES glslc HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin" REQUIRED)
else()
    find_program(GLSLC_EXECUTABLE NAMES glslc REQUIRED)
endif()

include(FetchContent)

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
    GIT_SHALLOW TRUE
)

set(GLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    glm
    GIT_REPOSITORY https://github.com/g-truc/glm.git
    GIT_TAG 1.0.1
    GIT_SHALLOW TRUE
)

FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.90.9
    GIT_SHALLOW TRUE
)

FetchContent_Declare(
    implot
    GIT_REPOSITORY https://github.com/epezent/implot.git
    GIT_TAG v0.16
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(glfw glm imgui implot)

add_library(imgui_implot STATIC
    "${imgui_SOURCE_DIR}/imgui.cpp"
    "${imgui_SOURCE_DIR}/imgui_draw.cpp"
    "${imgui_SOURCE_DIR}/imgui_tables.cpp"
    "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
    "${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp"
    "${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp"
    "${implot_SOURCE_DIR}/implot.cpp"
    "${implot_SOURCE_DIR}/implot_items.cpp"
)
target_include_directories(imgui_implot PUBLIC
    "${imgui_SOURCE_DIR}"
    "${imgui_SOURCE_DIR}/backends"
    "${implot_SOURCE_DIR}"
)
target_link_libraries(imgui_implot PUBLIC
    glfw
    Vulkan::Vulkan
)
target_compile_definitions(imgui_implot PRIVATE
    GLFW_INCLUDE_NONE
)
if(MSVC)
    target_compile_options(imgui_implot PRIVATE /W0)
endif()

# Core geometry & math library (shared with unit tests)
add_library(windtunnel_core STATIC
    src/geometry/AirfoilGenerator.cpp
    src/geometry/SdfGrid.cpp
)
target_include_directories(windtunnel_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(windtunnel_core PUBLIC
    glm::glm
)

# Shader compilation to SPIR-V
set(SHADER_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(SHADER_OUTPUT_DIR "${CMAKE_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_OUTPUT_DIR}")

set(SHADER_SOURCES
    "${SHADER_SOURCE_DIR}/lbm_init.comp"
    "${SHADER_SOURCE_DIR}/lbm_step_aa.comp"
    "${SHADER_SOURCE_DIR}/lbm_reduce.comp"
    "${SHADER_SOURCE_DIR}/lbm_macro_smoke.comp"
    "${SHADER_SOURCE_DIR}/lbm_refill.comp"
    "${SHADER_SOURCE_DIR}/lbm_sdf.comp"
    "${SHADER_SOURCE_DIR}/lbm_cp_profile.comp"
    "${SHADER_SOURCE_DIR}/lbm_lic.comp"
    "${SHADER_SOURCE_DIR}/tunnel.vert"
    "${SHADER_SOURCE_DIR}/tunnel.frag"
)

set(SHADER_COMMON
    "${SHADER_SOURCE_DIR}/lbm_common.glsl"
    "${SHADER_SOURCE_DIR}/lbm_bc.glsl"
)
set(COMPILED_SHADERS)

foreach(SHADER_PATH ${SHADER_SOURCES})
    get_filename_component(SHADER_NAME "${SHADER_PATH}" NAME)
    set(SPV_PATH "${SHADER_OUTPUT_DIR}/${SHADER_NAME}.spv")
    add_custom_command(
        OUTPUT "${SPV_PATH}"
        COMMAND "${GLSLC_EXECUTABLE}" -I "${SHADER_SOURCE_DIR}" -O "${SHADER_PATH}" -o "${SPV_PATH}"
        DEPENDS "${SHADER_PATH}" "${SHADER_COMMON}"
        COMMENT "Compiling GLSL shader ${SHADER_NAME}"
        VERBATIM
    )
    list(APPEND COMPILED_SHADERS "${SPV_PATH}")
endforeach()

add_custom_target(WindTunnelShaders DEPENDS ${COMPILED_SHADERS})

# Embed compiled SPIR-V shaders directly into the executable for single-file portability
set(EMBEDDED_SHADERS_CPP "${CMAKE_BINARY_DIR}/generated/EmbeddedShaders.cpp")
string(REPLACE ";" "|" COMPILED_SHADERS_PIPE "${COMPILED_SHADERS}")
add_custom_command(
    OUTPUT "${EMBEDDED_SHADERS_CPP}"
    COMMAND "${CMAKE_COMMAND}"
        "-DOUTPUT_CPP=${EMBEDDED_SHADERS_CPP}"
        "-DSPV_FILES_PIPE=${COMPILED_SHADERS_PIPE}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedShaders.cmake"
    DEPENDS ${COMPILED_SHADERS} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedShaders.cmake"
    COMMENT "Embedding compiled SPIR-V shaders into C++ source"
    VERBATIM
)

# Main application executable
set(WINDTUNNEL_APP_SOURCES
    src/main.cpp
    src/core/Application.cpp
    src/vulkan/VulkanContext.cpp
    src/vulkan/Swapchain.cpp
    src/sim/LbmSolver.cpp
    src/render/TunnelRenderer.cpp
    src/ui/OverlayUI.cpp
    "${EMBEDDED_SHADERS_CPP}"
)
if(WIN32)
    list(APPEND WINDTUNNEL_APP_SOURCES src/windows/WindTunnel.rc)
endif()
add_executable(WindTunnel ${WINDTUNNEL_APP_SOURCES})
add_dependencies(WindTunnel WindTunnelShaders)

target_include_directories(WindTunnel PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(WindTunnel PRIVATE
    windtunnel_core
    imgui_implot
    glfw
    glm::glm
    Vulkan::Vulkan
)
target_compile_definitions(WindTunnel PRIVATE
    GLM_FORCE_RADIANS
    GLM_FORCE_DEPTH_ZERO_TO_ONE
    WINDTUNNEL_SHADER_DIR="${SHADER_OUTPUT_DIR}"
)

if(MSVC)
    target_compile_options(WindTunnel PRIVATE /W4 /permissive-)
    target_compile_options(windtunnel_core PRIVATE /W4 /permissive-)
else()
    target_compile_options(WindTunnel PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(windtunnel_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Copy compiled SPIR-V shaders beside the executable for standalone runs
add_custom_command(TARGET WindTunnel POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:WindTunnel>/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${SHADER_OUTPUT_DIR}" "$<TARGET_FILE_DIR:WindTunnel>/shaders"
    COMMENT "Copying compiled SPIR-V shaders beside executable"
)

# Standalone install & CPack archive rules (single self-contained executable)
install(TARGETS WindTunnel RUNTIME DESTINATION .)

set(CPACK_PACKAGE_NAME "WindTunnel")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_INCLUDE_TOPLEVEL_DIRECTORY ON)
if(WIN32)
    set(CPACK_GENERATOR "ZIP")
    set(CPACK_PACKAGE_FILE_NAME "WindTunnel-v${PROJECT_VERSION}-win64")
else()
    set(CPACK_GENERATOR "TGZ")
    set(CPACK_PACKAGE_FILE_NAME "WindTunnel-v${PROJECT_VERSION}-linux-x64")
endif()
include(CPack)

if(WINDTUNNEL_BUILD_TESTS)
    enable_testing()
    add_executable(test_airfoil tests/test_airfoil.cpp)
    target_link_libraries(test_airfoil PRIVATE windtunnel_core glm::glm)
    add_test(NAME AirfoilGeneratorTests COMMAND test_airfoil)

    add_executable(test_mrt_bouzidi tests/test_mrt_bouzidi.cpp)
    target_link_libraries(test_mrt_bouzidi PRIVATE windtunnel_core glm::glm)
    add_test(NAME MrtAndBouzidiTests COMMAND test_mrt_bouzidi)

    add_executable(test_lbm_gpu
        tests/test_lbm_gpu.cpp
        src/vulkan/VulkanContext.cpp
        src/sim/LbmSolver.cpp
        "${EMBEDDED_SHADERS_CPP}"
    )
    add_dependencies(test_lbm_gpu WindTunnelShaders)
    target_include_directories(test_lbm_gpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(test_lbm_gpu PRIVATE windtunnel_core glfw glm::glm Vulkan::Vulkan)
    target_compile_definitions(test_lbm_gpu PRIVATE
        GLM_FORCE_RADIANS
        GLM_FORCE_DEPTH_ZERO_TO_ONE
        WINDTUNNEL_SHADER_DIR="${SHADER_OUTPUT_DIR}"
    )
    add_test(NAME LbmGpuStabilityTests COMMAND test_lbm_gpu)

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/benchmarks/test_cfd_benchmarks.cpp")
        add_executable(test_cfd_benchmarks
            tests/benchmarks/test_cfd_benchmarks.cpp
            src/vulkan/VulkanContext.cpp
            src/sim/LbmSolver.cpp
            "${EMBEDDED_SHADERS_CPP}"
        )
        add_dependencies(test_cfd_benchmarks WindTunnelShaders)
        target_include_directories(test_cfd_benchmarks PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(test_cfd_benchmarks PRIVATE windtunnel_core glfw glm::glm Vulkan::Vulkan)
        target_compile_definitions(test_cfd_benchmarks PRIVATE
            GLM_FORCE_RADIANS
            GLM_FORCE_DEPTH_ZERO_TO_ONE
            WINDTUNNEL_SHADER_DIR="${SHADER_OUTPUT_DIR}"
        )
        add_test(NAME CfdVerificationBenchmarks COMMAND test_cfd_benchmarks)
        set_tests_properties(CfdVerificationBenchmarks PROPERTIES LABELS "benchmark")
    endif()
endif()
