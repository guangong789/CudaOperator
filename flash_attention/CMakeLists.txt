set(FLASH_ATTENTION_KERNELS flash_attention_v0.cu)
add_cuda_operator_executable(flash_attention_v0 test_flash_attention.cu ${FLASH_ATTENTION_KERNELS})
target_compile_options(flash_attention_v0 PRIVATE
    $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xptxas=-v>
)

add_cuda_operator_executable(bm_flash_attention bm_flash_attention.cu ${FLASH_ATTENTION_KERNELS})
target_compile_definitions(bm_flash_attention PRIVATE FLASH_ATTENTION_BENCHMARK_BUILD_CONFIG="$<CONFIG>")

if(BUILD_TESTING)
    function(add_flash_attention_cases name batch heads length dim)
        foreach(mode IN ITEMS non_causal causal)
            add_cuda_operator_test(flash_attention v0 ${name}_${mode} flash_attention_v0
                ${batch} ${heads} ${length} ${dim} ${mode} default random)
        endforeach()
    endfunction()

    add_flash_attention_cases(baseline 1 2 256 64)
    add_flash_attention_cases(tail 1 2 67 64)
    add_flash_attention_cases(multi_head_tail 2 3 67 64)
    add_flash_attention_cases(singleton 1 1 1 64)
    add_flash_attention_cases(q_tile 1 2 16 64)
    add_flash_attention_cases(q_tile_plus_one 1 2 17 64)
    add_flash_attention_cases(kv_tile 1 2 32 64)
    add_flash_attention_cases(kv_tile_plus_one 1 2 33 64)
    add_flash_attention_cases(odd_head_dim 1 2 33 63)
    add_flash_attention_cases(wide_head_dim 1 2 67 128)
    add_cuda_operator_test(flash_attention v0 non_default_stream flash_attention_v0
        2 3 67 64 causal non_blocking random)
    foreach(mode IN ITEMS non_causal causal)
        add_cuda_operator_test(flash_attention v0 tile_max_${mode} flash_attention_v0
            1 1 67 64 ${mode} default changing_tile_max)
    endforeach()
endif()
