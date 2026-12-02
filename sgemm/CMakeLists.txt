set(SGEMM_KERNELS
    sgemm_v0.cu
    sgemm_v1.cu
    sgemm_v2.cu
    sgemm_v3.cu
    sgemm_v4.cu
    sgemm_v5.cu
)
add_cuda_operator_standalones(SGEMM_STANDALONE ${SGEMM_KERNELS})

find_package(CUDAToolkit REQUIRED)
add_cuda_operator_executable(bm_sgemm bm_sgemm.cu sgemm_v5.cu)
target_compile_definitions(bm_sgemm PRIVATE SGEMM_BENCHMARK_BUILD_CONFIG="$<CONFIG>")
target_link_libraries(bm_sgemm PRIVATE CUDA::cublas)

if(BUILD_TESTING)
    function(add_sgemm_test shape m k n)
        set(target test_sgemm_${shape})
        add_cuda_operator_executable(${target} test_sgemm.cu sgemm_v5.cu)
        target_compile_definitions(${target} PRIVATE
            SGEMM_V5_TEST_M=${m}
            SGEMM_V5_TEST_K=${k}
            SGEMM_V5_TEST_N=${n}
        )
        add_cuda_operator_test(sgemm ${shape} ${target})
    endfunction()

    add_sgemm_test(aligned 128 128 128)
    add_sgemm_test(tail 129 130 131)
endif()
