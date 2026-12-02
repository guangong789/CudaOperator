set(REDUCE_KERNELS
    reduce_v0.cu
    reduce_v1.cu
    reduce_v2.cu
    reduce_v3.cu
    reduce_v4.cu
    reduce_v5.cu
    reduce_v6.cu
    reduce_v7.cu
    reduce_cub.cu
)
add_cuda_operator_standalones("" ${REDUCE_KERNELS})

add_cuda_operator_executable(bm_reduce bm_reduce.cu reduce_v7.cu reduce_cub.cu)
target_compile_definitions(bm_reduce PRIVATE
    REDUCE_BENCHMARK
    REDUCE_BENCHMARK_BUILD_CONFIG="$<CONFIG>"
)

if(BUILD_TESTING)
    add_cuda_operator_executable(test_reduce test_reduce.cu reduce_v7.cu reduce_cub.cu)
    target_compile_definitions(test_reduce PRIVATE REDUCE_BENCHMARK REDUCE_TEST_N=65537)
    add_cuda_operator_test(reduce correctness test_reduce)
endif()
