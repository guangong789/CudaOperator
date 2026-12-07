cmake_minimum_required(VERSION 4.0)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures")
endif()

project(CUDA_Learning LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CUDA_STANDARD 20)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

include(CTest)
include(cmake/CudaOperatorTargets.cmake)

set(operator_modules sgemm reduce softmax flash_attention)
set(CUDA_OPERATOR_MODULE all CACHE STRING "Operator module to configure, or all")
set_property(CACHE CUDA_OPERATOR_MODULE PROPERTY STRINGS all ${operator_modules})

if(CUDA_OPERATOR_MODULE STREQUAL "all")
    foreach(module IN LISTS operator_modules)
        add_subdirectory(${module})
    endforeach()
elseif(CUDA_OPERATOR_MODULE IN_LIST operator_modules)
    add_subdirectory(${CUDA_OPERATOR_MODULE})
else()
    message(FATAL_ERROR
        "Unknown CUDA_OPERATOR_MODULE '${CUDA_OPERATOR_MODULE}'. Choose 'all' or a module from [${operator_modules}].")
endif()
