file(GLOB REDUCE_SOURCES *.cu)
list(REMOVE_ITEM REDUCE_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/bm_reduce.cu")

foreach(source_file ${REDUCE_SOURCES})
    get_filename_component(exe_name ${source_file} NAME_WE)
    
    add_executable(${exe_name} ${source_file})

    target_include_directories(${exe_name}
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
    
    target_compile_options(${exe_name} PRIVATE
        $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-g -G>
        $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-lineinfo -Xptxas=-v>
    )

    # target_link_libraries(${exe_name} PRIVATE cublas)
endforeach()

add_executable(bm_reduce bm_reduce.cu reduce_v7.cu reduce_cub.cu)

target_include_directories(bm_reduce PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/include
)

target_compile_definitions(bm_reduce PRIVATE
    REDUCE_BENCHMARK
    REDUCE_BENCHMARK_BUILD_CONFIG="$<CONFIG>"
)

target_compile_options(bm_reduce PRIVATE
    $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-g -G>
    $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-lineinfo>
)
