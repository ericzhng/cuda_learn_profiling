cmake_minimum_required(VERSION 3.20)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

project(cuda_learning LANGUAGES CXX CUDA)

if(CMAKE_GENERATOR MATCHES "Visual Studio")
    set(CMAKE_VS_GLOBALS "VcpkgApplocalDeps=false")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(ENABLE_CUDA_LINEINFO "Embed CUDA line info in non-Debug builds for profiling" ON)

find_package(CUDAToolkit REQUIRED)
find_package(OpenMP)

# Device debug symbols (-G) in Debug; -lineinfo in Release/RelWithDebInfo for profiling
add_compile_options(
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>,$<BOOL:${ENABLE_CUDA_LINEINFO}>>:-lineinfo>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${MSVC}>>:-Xcompiler=/utf-8>
)

# Keep all built executables in a predictable location under build/bin
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Extern OpenGL / GLUT interface target
add_library(extern_gl INTERFACE)
target_include_directories(extern_gl INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/extern/GL/include"
)

find_package(OpenGL REQUIRED)
target_link_libraries(extern_gl INTERFACE OpenGL::GL)

if(WIN32)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(GLUT_LIB_NAME "glut64.lib")
        set(GLUT_DLL_NAME "glut64.dll")
    else()
        set(GLUT_LIB_NAME "glut32.lib")
        set(GLUT_DLL_NAME "glut32.dll")
    endif()

    set(GLUT_LIB_PATH "${CMAKE_CURRENT_SOURCE_DIR}/extern/GL/lib/${GLUT_LIB_NAME}")
    set(GLUT_DLL_PATH "${CMAKE_CURRENT_SOURCE_DIR}/extern/GL/bin/${GLUT_DLL_NAME}")

    if(EXISTS "${GLUT_LIB_PATH}")
        target_link_directories(extern_gl INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/extern/GL/lib")
        target_link_libraries(extern_gl INTERFACE "${GLUT_LIB_PATH}")
    else()
        message(WARNING "GLUT library not found at ${GLUT_LIB_PATH}")
    endif()
else()
    find_package(GLUT REQUIRED)
    target_link_libraries(extern_gl INTERFACE GLUT::GLUT)
endif()

# Common headers from src/common (book.h, cpu_anim.h, cpu_bitmap.h, gpu_anim.h)
add_library(cuda_common INTERFACE)
target_include_directories(cuda_common INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/common"
)
target_link_libraries(cuda_common INTERFACE extern_gl)
if(TARGET CUDA::nvtx3)
    target_link_libraries(cuda_common INTERFACE CUDA::nvtx3)
endif()
if(OpenMP_CXX_FOUND)
    target_compile_options(cuda_common INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:${OpenMP_CXX_FLAGS}>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${MSVC}>>:-Xcompiler=${OpenMP_CXX_FLAGS}>
    )
    if(NOT MSVC)
        target_link_libraries(cuda_common INTERFACE OpenMP::OpenMP_CXX)
    endif()
endif()

add_subdirectory(src)
