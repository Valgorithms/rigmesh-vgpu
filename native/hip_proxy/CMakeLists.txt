cmake_minimum_required(VERSION 3.16)
project(rigmesh_vgpu_hip C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

option(RIGMESH_BUILD_TESTS "Build AMD HIP proxy tests" ON)

add_library(rigmesh_vgpu_hip SHARED rigmesh_hip_proxy.c)
target_include_directories(rigmesh_vgpu_hip PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

if(WIN32)
    target_sources(rigmesh_vgpu_hip PRIVATE rigmesh_hip_proxy.def)
    target_link_libraries(rigmesh_vgpu_hip PRIVATE ws2_32)
else()
    target_link_libraries(rigmesh_vgpu_hip PRIVATE ${CMAKE_DL_LIBS})
    target_compile_options(rigmesh_vgpu_hip PRIVATE -Wall -Wextra -Wpedantic -fvisibility=hidden)
endif()

if(RIGMESH_BUILD_TESTS)
    enable_testing()
    add_executable(test_hip_proxy tests/test_hip_proxy.c)
    target_link_libraries(test_hip_proxy PRIVATE rigmesh_vgpu_hip)
    if(NOT WIN32)
        target_compile_options(test_hip_proxy PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME rigmesh_vgpu_hip_proxy COMMAND test_hip_proxy)
    set_tests_properties(rigmesh_vgpu_hip_proxy PROPERTIES
        ENVIRONMENT "RIGMESH_VGPU_MEMORY_MB=12288"
    )
endif()
