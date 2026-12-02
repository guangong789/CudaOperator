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

function(add_cuda_operator_standalones standalone_definition)
    foreach(source IN LISTS ARGN)
        get_filename_component(target "${source}" NAME_WE)
        add_cuda_operator_executable(${target} "${source}")
        if(NOT "${standalone_definition}" STREQUAL "")
            target_compile_definitions(${target} PRIVATE "${standalone_definition}")
        endif()
        target_compile_options(${target} PRIVATE
            $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xptxas=-v>
        )
    endforeach()
endfunction()

function(add_cuda_operator_test module test_case target)
    set(name "${module}.${test_case}")
    add_test(NAME "${name}" COMMAND "${target}")
    set_tests_properties("${name}" PROPERTIES LABELS "gpu;${module}")

    set(check_target "check_${module}")
    if(NOT TARGET "${check_target}")
        add_custom_target("${check_target}"
            COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${CMAKE_BINARY_DIR}"
                --build-config "$<CONFIG>" --output-on-failure --no-tests=error -L "^${module}$"
            USES_TERMINAL
            VERBATIM
        )
    endif()
    add_dependencies("${check_target}" "${target}")
endfunction()
