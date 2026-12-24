cmake_minimum_required(VERSION 3.16)
project(rigmesh_vgpu_icd C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

set(VULKAN_HEADERS_DIR "" CACHE PATH "Optional path to Khronos Vulkan-Headers include directory (for headers-only DLL builds)")
option(RIGMESH_BUILD_TESTS "Build Vulkan loader integration tests" ON)

if(VULKAN_HEADERS_DIR)
    set(RIGMESH_VK_INCLUDE_DIRS "${VULKAN_HEADERS_DIR}")
else()
    find_package(Vulkan REQUIRED)
    set(RIGMESH_VK_INCLUDE_DIRS "${Vulkan_INCLUDE_DIRS}")
endif()

add_library(rigmesh_vgpu_icd SHARED rigmesh_vgpu_icd.c)
target_include_directories(rigmesh_vgpu_icd PRIVATE ${RIGMESH_VK_INCLUDE_DIRS})
if(WIN32)
    target_sources(rigmesh_vgpu_icd PRIVATE rigmesh_vgpu_icd.def)
    target_link_libraries(rigmesh_vgpu_icd PRIVATE ws2_32)
else()
    target_link_libraries(rigmesh_vgpu_icd PRIVATE ${CMAKE_DL_LIBS})
    target_compile_options(rigmesh_vgpu_icd PRIVATE -Wall -Wextra -Wpedantic -fvisibility=hidden)
endif()

set(RIGMESH_ICD_LIBRARY_PATH "$<TARGET_FILE:rigmesh_vgpu_icd>")
configure_file(rigmesh_vgpu_icd.json.in "${CMAKE_CURRENT_BINARY_DIR}/rigmesh_vgpu_icd.json.tmpl" @ONLY)

add_custom_command(
    TARGET rigmesh_vgpu_icd POST_BUILD
    COMMAND ${CMAKE_COMMAND}
        -DINPUT=${CMAKE_CURRENT_BINARY_DIR}/rigmesh_vgpu_icd.json.tmpl
        -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/rigmesh_vgpu_icd.json
        -DLIB_PATH=$<TARGET_FILE:rigmesh_vgpu_icd>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/write_manifest.cmake
    COMMENT "Generating Khronos Vulkan ICD manifest"
)

if(RIGMESH_BUILD_TESTS AND NOT VULKAN_HEADERS_DIR)
    enable_testing()
    add_executable(test_icd_loader tests/test_icd_loader.c)
    target_include_directories(test_icd_loader PRIVATE ${RIGMESH_VK_INCLUDE_DIRS})
    target_link_libraries(test_icd_loader PRIVATE Vulkan::Vulkan)
    if(NOT WIN32)
        target_compile_options(test_icd_loader PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME rigmesh_vgpu_icd_loader COMMAND test_icd_loader)
    set_tests_properties(rigmesh_vgpu_icd_loader PROPERTIES
        ENVIRONMENT "VK_ICD_FILENAMES=${CMAKE_CURRENT_BINARY_DIR}/rigmesh_vgpu_icd.json;RIGMESH_VGPU_MEMORY_MB=12288"
    )

    if(EXISTS "/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so")
        add_test(NAME rigmesh_vgpu_real_vulkan_compute_switch COMMAND test_icd_loader --real-compute)
        set_tests_properties(rigmesh_vgpu_real_vulkan_compute_switch PROPERTIES
            ENVIRONMENT "VK_ICD_FILENAMES=${CMAKE_CURRENT_BINARY_DIR}/rigmesh_vgpu_icd.json;RIGMESH_VGPU_MEMORY_MB=12288;RIGMESH_VGPU_BACKENDS=local:lvp.0=/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so,local:lvp.1=/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so"
        )
    endif()
endif()
