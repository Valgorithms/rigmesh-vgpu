cmake_minimum_required(VERSION 3.16)
project(rigmesh_vgpu_opencl_icd C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

set(OPENCL_HEADERS_DIR "" CACHE PATH "Optional path to Khronos OpenCL-Headers include directory (for headers-only builds)")
set(OPENCL_ICD_HEADERS_DIR "" CACHE PATH "Optional extra include directory for CL/cl_icd.h if separate from OPENCL_HEADERS_DIR")
option(RIGMESH_BUILD_TESTS "Build OpenCL ICD loader integration tests" ON)

if(OPENCL_HEADERS_DIR)
    set(RIGMESH_CL_INCLUDE_DIRS "${OPENCL_HEADERS_DIR}")
    if(OPENCL_ICD_HEADERS_DIR)
        list(APPEND RIGMESH_CL_INCLUDE_DIRS "${OPENCL_ICD_HEADERS_DIR}")
    endif()
else()
    find_package(OpenCL REQUIRED)
    set(RIGMESH_CL_INCLUDE_DIRS "${OpenCL_INCLUDE_DIRS}")
endif()

add_library(rigmesh_vgpu_opencl_icd SHARED rigmesh_vgpu_opencl_icd.c)
target_include_directories(rigmesh_vgpu_opencl_icd PRIVATE ${RIGMESH_CL_INCLUDE_DIRS})

if(WIN32)
    target_sources(rigmesh_vgpu_opencl_icd PRIVATE rigmesh_vgpu_opencl_icd.def)
    target_link_libraries(rigmesh_vgpu_opencl_icd PRIVATE ws2_32)
else()
    target_link_libraries(rigmesh_vgpu_opencl_icd PRIVATE ${CMAKE_DL_LIBS})
    target_compile_options(rigmesh_vgpu_opencl_icd PRIVATE -Wall -Wextra -Wpedantic -fvisibility=hidden)
endif()

configure_file(rigmesh_opencl.icd.in "${CMAKE_CURRENT_BINARY_DIR}/rigmesh_opencl.icd.tmpl" @ONLY)

add_custom_command(
    TARGET rigmesh_vgpu_opencl_icd POST_BUILD
    COMMAND ${CMAKE_COMMAND}
        -DINPUT=${CMAKE_CURRENT_BINARY_DIR}/rigmesh_opencl.icd.tmpl
        -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/rigmesh_opencl.icd
        -DOUTPUT_DIR_FILE=${CMAKE_CURRENT_BINARY_DIR}/icd_vendors/rigmesh_opencl.icd
        -DLIB_PATH=$<TARGET_FILE:rigmesh_vgpu_opencl_icd>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/write_manifest.cmake
    COMMENT "Generating OpenCL ICD manifest"
)

if(RIGMESH_BUILD_TESTS AND NOT OPENCL_HEADERS_DIR)
    enable_testing()
    add_executable(test_opencl_icd tests/test_opencl_icd.c)
    target_include_directories(test_opencl_icd PRIVATE ${RIGMESH_CL_INCLUDE_DIRS})
    target_link_libraries(test_opencl_icd PRIVATE OpenCL::OpenCL)
    if(NOT WIN32)
        target_compile_options(test_opencl_icd PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME rigmesh_vgpu_opencl_icd COMMAND test_opencl_icd)
    set_tests_properties(rigmesh_vgpu_opencl_icd PROPERTIES
        ENVIRONMENT "OCL_ICD_VENDORS=${CMAKE_CURRENT_BINARY_DIR}/icd_vendors;RIGMESH_VGPU_MEMORY_MB=12288"
    )
endif()
