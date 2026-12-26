cmake_minimum_required(VERSION 3.16)
project(rigmesh_vgpu_cuda C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

option(RIGMESH_BUILD_TESTS "Build CUDA Driver proxy tests" ON)

add_library(rigmesh_vgpu_cuda SHARED rigmesh_cuda_proxy.c)
target_include_directories(rigmesh_vgpu_cuda PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

if(WIN32)
    target_sources(rigmesh_vgpu_cuda PRIVATE rigmesh_cuda_proxy.def)
    target_link_libraries(rigmesh_vgpu_cuda PRIVATE ws2_32)
else()
    target_link_libraries(rigmesh_vgpu_cuda PRIVATE ${CMAKE_DL_LIBS})
    target_compile_options(rigmesh_vgpu_cuda PRIVATE -Wall -Wextra -Wpedantic -fvisibility=hidden)
endif()

if(RIGMESH_BUILD_TESTS)
    enable_testing()
    add_executable(test_cuda_proxy tests/test_cuda_proxy.c)
    target_link_libraries(test_cuda_proxy PRIVATE rigmesh_vgpu_cuda)
    if(NOT WIN32)
        target_compile_options(test_cuda_proxy PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME rigmesh_vgpu_cuda_proxy COMMAND test_cuda_proxy)
    set_tests_properties(rigmesh_vgpu_cuda_proxy PROPERTIES
        ENVIRONMENT "RIGMESH_VGPU_MEMORY_MB=12288"
    )
endif()
