#pragma once

#include "cuda_check.cuh"

#include <cstdio>
#include <exception>
#include <string>
#include <utility>

namespace cuda_helper {
    class CudaEventTimer {
    public:
        CudaEventTimer() {
            CUDA_CHECK(cudaEventCreate(&start_));
            try {
                CUDA_CHECK(cudaEventCreate(&stop_));
            } catch (...) {
                cleanup_noexcept(start_, start_cleanup_error_, "start");
                throw;
            }
        }

        ~CudaEventTimer() noexcept {
            cleanup_noexcept(stop_, stop_cleanup_error_, "stop");
            cleanup_noexcept(start_, start_cleanup_error_, "start");
        }

        CudaEventTimer(const CudaEventTimer&) = delete;
        CudaEventTimer& operator=(const CudaEventTimer&) = delete;

        void close() {
            destroy_once(stop_, stop_cleanup_error_);
            destroy_once(start_, start_cleanup_error_);
            std::string errors;
            append_error(errors, "stop", stop_cleanup_error_);
            append_error(errors, "start", start_cleanup_error_);
            if (!errors.empty()) throw std::runtime_error(errors);
        }

        template<class Launch>
        float measure_ms(cudaStream_t stream, Launch&& launch) {
            if (!start_ || !stop_) {
                throw std::logic_error("CUDA Event timer cannot measure after cleanup has begun");
            }
            CUDA_CHECK(cudaEventRecord(start_, stream));
            std::forward<Launch>(launch)();
            CUDA_CHECK(cudaEventRecord(stop_, stream));
            CUDA_CHECK(cudaEventSynchronize(stop_));
            float elapsed_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_, stop_));
            return elapsed_ms;
        }

    private:
        static void destroy_once(cudaEvent_t& handle, std::exception_ptr& error) noexcept {
            if (!handle) return;
            const cudaEvent_t event = std::exchange(handle, nullptr);
            try {
                CUDA_CHECK(cudaEventDestroy(event));
            } catch (...) {
                error = std::current_exception();
            }
        }

        static void append_error(std::string& errors, const char* name,
            const std::exception_ptr& error) {
            if (!error) return;
            if (!errors.empty()) errors += '\n';
            errors += std::string(name) + " Event cleanup unconfirmed: ";
            try {
                std::rethrow_exception(error);
            } catch (const std::exception& failure) {
                errors += failure.what();
            } catch (...) {
                errors += "unknown exception";
            }
        }

        static void cleanup_noexcept(cudaEvent_t& handle, std::exception_ptr& error,
            const char* name) noexcept {
            if (!handle) return;  // Explicit close() already attempted this handle.
            destroy_once(handle, error);
            if (!error) return;
            try {
                std::rethrow_exception(error);
            } catch (const std::exception& failure) {
                std::fprintf(stderr, "%s Event cleanup unconfirmed: %s\n", name, failure.what());
            } catch (...) {
                std::fprintf(stderr, "%s Event cleanup unconfirmed: unknown exception\n", name);
            }
        }

        cudaEvent_t start_ = nullptr;
        cudaEvent_t stop_ = nullptr;
        std::exception_ptr start_cleanup_error_;
        std::exception_ptr stop_cleanup_error_;
    };
}
