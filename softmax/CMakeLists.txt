set(SOFTMAX_KERNELS
    softmax_v0.cu
    softmax_v1.cu
    softmax_v2.cu
    softmax_v3.cu
    softmax_v4.cu
    softmax_v5.cu
)
add_cuda_operator_standalones(run_softmax.cu ${SOFTMAX_KERNELS})
# Preserve the three default comparisons of the v0-v3 executables.
foreach(number RANGE 0 3)
    target_compile_definitions(softmax_v${number} PRIVATE SOFTMAX_VERIFY_STANDALONE)
endforeach()

add_cuda_operator_executable(bm_softmax bm_softmax.cu ${SOFTMAX_KERNELS})
target_compile_definitions(bm_softmax PRIVATE SOFTMAX_BENCHMARK_BUILD_CONFIG="$<CONFIG>")

if(BUILD_TESTING)
    function(add_softmax_test_executable version target)
        add_cuda_operator_executable(${target} test_softmax.cu softmax_${version}.cu)
        target_compile_definitions(${target} PRIVATE
            TEST_LAUNCH=launch_softmax_${version}
            TEST_KERNEL="softmax_${version}"
            ${ARGN}
        )
    endfunction()

    foreach(number RANGE 0 5)
        set(version v${number})
        set(target test_softmax_${version})
        add_softmax_test_executable(${version} ${target})
        foreach(input IN ITEMS random constant wide_logits shifted_peaks)
            add_cuda_operator_test(softmax ${version} ${input} ${target} ${input})
        endforeach()

        add_softmax_test_executable(${version} ${target}_128 SOFTMAX_TEST_M=8 SOFTMAX_TEST_N=128)
        add_cuda_operator_test(softmax ${version} width_128 ${target}_128 shifted_peaks)

        if(number GREATER_EQUAL 4)
            add_softmax_test_executable(${version} ${target}_132 SOFTMAX_TEST_M=8 SOFTMAX_TEST_N=132)
            add_cuda_operator_test(softmax ${version} vector_tail ${target}_132 shifted_peaks)
        endif()
    endforeach()
endif()
