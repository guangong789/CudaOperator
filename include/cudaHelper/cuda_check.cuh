#pragma once

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace cuda_helper {
    inline void check_cuda(cudaError_t status, const char* expression, const char* file, int line) {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorName(status)
                + " (" + cudaGetErrorString(status) + ") from " + expression
                + " at " + file + ":" + std::to_string(line));
        }
    }
}

#define CUDA_CHECK(call) ::cuda_helper::check_cuda((call), #call, __FILE__, __LINE__)
