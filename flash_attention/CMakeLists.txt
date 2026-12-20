set(FLASH_ATTENTION_KERNELS
    flash_attention_v0.cu
    flash_attention_v1.cu
    flash_attention_v2.cu
)
add_cuda_operator_standalones(test_flash_attention.cu ${FLASH_ATTENTION_KERNELS})
target_sources(flash_attention_v2 PRIVATE flash_attention_v1.cu)
target_compile_definitions(flash_attention_v2 PRIVATE TEST_FLASH_ATTENTION_V2)

add_cuda_operator_executable(bm_flash_attention bm_flash_attention.cu ${FLASH_ATTENTION_KERNELS})
target_compile_definitions(bm_flash_attention PRIVATE
    FLASH_ATTENTION_BENCHMARK_BUILD_CONFIG="$<CONFIG>"
    FLASH_ATTENTION_BENCHMARK_CUDA_ARCHITECTURES="$<JOIN:$<TARGET_PROPERTY:CUDA_ARCHITECTURES>,$<COMMA>>"
)

if(BUILD_TESTING)
    function(add_flash_attention_cases version name batch heads length dim)
        foreach(mode IN ITEMS non_causal causal)
            add_cuda_operator_test(flash_attention ${version} ${name}_${mode} flash_attention_${version}
                ${batch} ${heads} ${length} ${dim} ${mode} default random)
        endforeach()
    endfunction()

    foreach(version IN ITEMS v0 v1 v2)
        add_flash_attention_cases(${version} baseline 1 2 256 64)
        add_flash_attention_cases(${version} tail 1 2 67 64)
        add_flash_attention_cases(${version} multi_head_tail 2 3 67 64)
        add_flash_attention_cases(${version} singleton 1 1 1 64)
        add_flash_attention_cases(${version} q_tile 1 2 16 64)
        add_flash_attention_cases(${version} q_tile_plus_one 1 2 17 64)
        add_flash_attention_cases(${version} kv_tile 1 2 32 64)
        add_flash_attention_cases(${version} kv_tile_plus_one 1 2 33 64)
        add_flash_attention_cases(${version} odd_head_dim 1 2 33 63)
        add_flash_attention_cases(${version} wide_head_dim 1 2 67 128)
        add_flash_attention_cases(${version} long_seq 1 1 513 64)
        add_cuda_operator_test(flash_attention ${version} non_default_stream flash_attention_${version}
            2 3 67 64 causal non_blocking random)
        foreach(mode IN ITEMS non_causal causal)
            add_cuda_operator_test(flash_attention ${version} tile_max_${mode} flash_attention_${version}
                1 1 67 64 ${mode} default changing_tile_max)
        endforeach()
    endforeach()

    add_flash_attention_cases(v1 fewer_dimensions_than_lanes 1 2 33 7)
    add_flash_attention_cases(v1 swizzle_one_segment 1 2 33 32)
    add_flash_attention_cases(v1 swizzle_three_segments 1 2 67 96)
    add_flash_attention_cases(v1 swizzle_fallback 1 2 67 65)

    add_flash_attention_cases(v2 default_shape 4 8 1024 64)
    add_flash_attention_cases(v2 partial_score_owners 1 2 7 64)
    add_flash_attention_cases(v2 narrow_fallback 1 2 33 7)
    foreach(mode IN ITEMS non_causal causal)
        add_cuda_operator_test(flash_attention v2 constant_tile_max_${mode} flash_attention_v2
            1 2 67 64 ${mode} default constant_tile_max)
    endforeach()
    add_cuda_operator_test(flash_attention v2 launch_limits flash_attention_v2 --check-launch-limits)
endif()

add_cuda_operator_executable(flash_attention_cached
    test_flash_attention_cached.cu flash_attention_cached.cu)
target_compile_options(flash_attention_cached PRIVATE
    $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xptxas=-v>
)
if(BUILD_TESTING)
    foreach(mode IN ITEMS cpu invalid)
        add_test(NAME flash_attention.cached.${mode} COMMAND flash_attention_cached --${mode})
        set_tests_properties(flash_attention.cached.${mode} PROPERTIES LABELS "flash_attention.cached")
    endforeach()
    add_cuda_operator_test(flash_attention cached gpu flash_attention_cached --gpu)
endif()

foreach(target IN ITEMS test_flash_attention_decode benchmark_flash_attention_decode)
    add_cuda_operator_executable(${target} ${target}.cu
        flash_attention_decode.cu flash_attention_cached.cu)
    target_compile_options(${target} PRIVATE
        $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xptxas=-v>)
endforeach()
if(BUILD_TESTING)
    add_cuda_operator_test(flash_attention decode correctness test_flash_attention_decode)
endif()

foreach(target IN ITEMS test_flash_attention_splitkv benchmark_flash_attention_splitkv)
    add_cuda_operator_executable(${target} ${target}.cu
        flash_attention_splitkv.cu flash_attention_decode.cu flash_attention_cached.cu)
    target_compile_options(${target} PRIVATE
        $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xptxas=-v>)
endforeach()
if(BUILD_TESTING)
    add_cuda_operator_test(flash_attention splitkv correctness test_flash_attention_splitkv)
endif()
