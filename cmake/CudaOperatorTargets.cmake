add_library(cuda_operator_options INTERFACE)
target_include_directories(cuda_operator_options INTERFACE "${PROJECT_SOURCE_DIR}/include")
target_compile_options(cuda_operator_options INTERFACE
    "$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-g;-G>"
    $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-lineinfo>
)

function(add_cuda_operator_executable target)
    add_executable(${target} ${ARGN})
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(${target} PRIVATE cuda_operator_options)
endfunction()

function(add_cuda_operator_standalones runner)
    foreach(source IN LISTS ARGN)
        get_filename_component(target "${source}" NAME_WE)
        add_cuda_operator_executable(${target} "${runner}" "${source}")
        target_compile_definitions(${target} PRIVATE
            RUN_LAUNCH=launch_${target}
            RUN_KERNEL="${target}"
        )
        target_compile_options(${target} PRIVATE
            $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xptxas=-v>
        )
    endforeach()
endfunction()

function(add_cuda_operator_check check_target label_pattern target)
    if(NOT TARGET "${check_target}")
        add_custom_target("${check_target}"
            COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${CMAKE_BINARY_DIR}"
                --build-config "$<CONFIG>" --verbose --no-tests=error -L "${label_pattern}"
            USES_TERMINAL
            VERBATIM
        )
    endif()
    add_dependencies("${check_target}" "${target}")
endfunction()

function(add_cuda_operator_test module version test_case target)
    set(suite "${module}.${version}")
    set(name "${suite}.${test_case}")
    add_test(NAME "${name}" COMMAND "${target}" ${ARGN})
    set_tests_properties("${name}" PROPERTIES LABELS "gpu;${module};${suite}")

    add_cuda_operator_check("check_${module}" "^${module}$" "${target}")
    add_cuda_operator_check("check_${module}_${version}" "^${module}[.]${version}$" "${target}")
endfunction()
