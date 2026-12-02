set(FLASH_ATTENTION_KERNELS flash_attention_v0.cu)
add_cuda_operator_standalones(FLASH_ATTENTION_STANDALONE ${FLASH_ATTENTION_KERNELS})

add_cuda_operator_executable(bm_flash_attention bm_flash_attention.cu ${FLASH_ATTENTION_KERNELS})
target_compile_definitions(bm_flash_attention PRIVATE FLASH_ATTENTION_BENCHMARK_BUILD_CONFIG="$<CONFIG>")

if(BUILD_TESTING)
    add_cuda_operator_test(flash_attention v0 flash_attention_v0)
endif()
