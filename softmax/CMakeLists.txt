set(SOFTMAX_KERNELS
    softmax_v0.cu
    softmax_v1.cu
    softmax_v2.cu
    softmax_v3.cu
    softmax_v4.cu
    softmax_v5.cu
)
add_cuda_operator_standalones(SOFTMAX_STANDALONE ${SOFTMAX_KERNELS})

add_cuda_operator_executable(bm_softmax bm_softmax.cu ${SOFTMAX_KERNELS})
target_compile_definitions(bm_softmax PRIVATE SOFTMAX_BENCHMARK_BUILD_CONFIG="$<CONFIG>")

if(BUILD_TESTING)
    foreach(version RANGE 0 3)
        add_cuda_operator_test(softmax v${version} softmax_v${version})
    endforeach()
endif()
