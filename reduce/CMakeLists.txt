function(add_reduce_executable target version driver)
    if(version MATCHES "^v[0-3]$")
        set(values_per_thread 1)
    else()
        set(values_per_thread NUM_PER_THREAD)
    endif()
    add_cuda_operator_executable(${target} ${driver} reduce_${version}.cu)
    target_compile_definitions(${target} PRIVATE
        REDUCE_LAUNCH=launch_reduce_${version}
        REDUCE_VALUES_PER_THREAD=${values_per_thread}
    )
endfunction()

foreach(version IN ITEMS v0 v1 v2 v3 v4 v5 v6 v7 cub)
    set(target reduce_${version})
    add_reduce_executable(${target} ${version} run_reduce.cu)
    target_compile_options(${target} PRIVATE
        $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xptxas=-v>
    )
endforeach()

add_cuda_operator_executable(bm_reduce bm_reduce.cu reduce_v7.cu reduce_cub.cu)
target_compile_definitions(bm_reduce PRIVATE REDUCE_BENCHMARK_BUILD_CONFIG="$<CONFIG>")

if(BUILD_TESTING)
    function(add_reduce_tests version extent)
        set(target test_reduce_${version}_${extent})
        add_reduce_executable(${target} ${version} test_reduce.cu)
        target_compile_definitions(${target} PRIVATE
            REDUCE_TEST_N=${extent}
            TEST_KERNEL="reduce_${version}"
        )
        foreach(length IN LISTS ARGN)
            add_cuda_operator_test(reduce ${version} n${length} ${target} ${length})
        endforeach()
    endfunction()

    foreach(version IN ITEMS v0 v1 v2 v3)
        add_reduce_tests(${version} 262144 1 255 256 257 65537 262143 262144)
        add_reduce_tests(${version} 262145 262145)
    endforeach()

    foreach(version IN ITEMS v4 v5 v6 v7 cub)
        add_reduce_tests(${version} 262144 1 2047 2048 2049 65537 262143 262144)
        add_reduce_tests(${version} 262145 262145)
    endforeach()

    foreach(version IN ITEMS v4 v7 cub)
        add_reduce_tests(${version} 1048576 1048576)
        add_reduce_tests(${version} 16777216 16777216)
        add_reduce_tests(${version} 33554432 33554431 33554432)
        add_reduce_tests(${version} 33554433 33554433)
        add_reduce_tests(${version} 67108864 67108864)
    endforeach()
endif()
