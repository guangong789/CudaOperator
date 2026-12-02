set(SGEMM_KERNELS
    sgemm_v0.cu
    sgemm_v1.cu
    sgemm_v2.cu
    sgemm_v3.cu
    sgemm_v4.cu
    sgemm_v5.cu
)
add_cuda_operator_standalones(run_sgemm.cu ${SGEMM_KERNELS})
# Preserve the default CPU comparison of the v4 executable.
target_compile_definitions(sgemm_v4 PRIVATE SGEMM_VERIFY_STANDALONE)

find_package(CUDAToolkit REQUIRED)
add_cuda_operator_executable(bm_sgemm bm_sgemm.cu sgemm_v5.cu)
target_compile_definitions(bm_sgemm PRIVATE SGEMM_BENCHMARK_BUILD_CONFIG="$<CONFIG>")
target_link_libraries(bm_sgemm PRIVATE CUDA::cublas)

if(BUILD_TESTING)
    function(add_sgemm_test version shape m k n)
        if(version STREQUAL "v5")
            set(target test_sgemm_${shape})
        else()
            set(target test_sgemm_${version}_${shape})
        endif()
        add_cuda_operator_executable(${target} test_sgemm.cu sgemm_${version}.cu)
        target_compile_definitions(${target} PRIVATE
            SGEMM_TEST_M=${m}
            SGEMM_TEST_K=${k}
            SGEMM_TEST_N=${n}
            TEST_LAUNCH=launch_sgemm_${version}
            TEST_KERNEL="sgemm_${version}"
        )
        add_cuda_operator_test(sgemm ${version} ${shape} ${target})
    endfunction()

    foreach(number RANGE 0 5)
        set(version v${number})
        add_sgemm_test(${version} singleton 1 1 1)
        add_sgemm_test(${version} aligned 128 128 128)
        add_sgemm_test(${version} tail 129 130 131)
        add_sgemm_test(${version} tile_boundary 257 257 257)
        add_sgemm_test(${version} skinny_k 1024 8 1024)
        add_sgemm_test(${version} rectangular 67 257 35)
    endforeach()

    add_sgemm_test(v5 odd_square 131 131 131)
    add_sgemm_test(v5 huge_k 256 4096 256)
    add_sgemm_test(v5 transformer 512 768 768)
    add_sgemm_test(v5 irregular 789 567 678)
    add_sgemm_test(v5 multi_tile_tail 1025 1026 1027)
endif()
