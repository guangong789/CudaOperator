#include <stdexcept>

#include <flash_attention_global.cuh>

#ifdef FLASH_ATTENTION_STANDALONE
#include <exception>
#include <memory>

#include <cudaHelper/cuda_check.cuh>
#endif

constexpr int WARP_SIZE{32};

template <int BLOCK_Q, int BLOCK_K>
__global__ void flash_attention_v0(
    const float* q, const float* k, const float* v,
    float* output, float* row_max, float* row_sum,
    int seq_len, int head_dim, bool causal
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    const size_t head_row_offset = static_cast<size_t>(blockIdx.x) * seq_len;
    const size_t head_offset = head_row_offset * head_dim;

    extern __shared__ float shared[];
    float *shared_k = shared;
    float *shared_v = shared_k + BLOCK_K * head_dim;
    float* shared_q = shared_v + BLOCK_K * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    for (int kv_start = 0; kv_start < seq_len; ) {
        const int kv_rows = min(BLOCK_K, seq_len - kv_start);
        const int elements = kv_rows * head_dim;

        for (int idx = tid; idx < elements; idx += threads) {
            const int local_row = idx / head_dim;
            const int d = idx % head_dim;
            const size_t global_idx = head_offset + static_cast<size_t>(kv_start + local_row) * head_dim + d;

            shared_k[idx] = k[global_idx];
            shared_v[idx] = v[global_idx];
        }
        __syncthreads();

        for (int q_start = 0; q_start < seq_len; ) {
            const int q_rows = min(BLOCK_Q, seq_len - q_start);

            const size_t q_offset = head_offset + static_cast<size_t>(q_start) * head_dim;
            for (int idx = tid; idx < q_rows * head_dim; idx += threads) {
                shared_q[idx] = q[q_offset + idx];
            }
            __syncthreads();

            if (tid < q_rows) {
                const int r = tid;
                const int q_pos = q_start + r;
                const int visible_kv_rows = causal ? min(kv_rows, q_pos - kv_start + 1) : kv_rows;

                float scores[BLOCK_K];
                for (int c = 0; c < visible_kv_rows; ++c) {
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += shared_q[r * head_dim + d] * shared_k[c * head_dim + d];
                    }
                    scores[c] = dot * scale;
                }

                if (visible_kv_rows > 0) {
                    float tile_m = scores[0];
                    for (int c = 1; c < visible_kv_rows; ++c) {
                        tile_m = fmaxf(tile_m, scores[c]);
                    }

                    float tile_l = 0.0f;
                    for (int c = 0; c < visible_kv_rows; ++c) {
                        const float weight = expf(scores[c] - tile_m);
                        scores[c] = weight;
                        tile_l += weight;
                    }

                    for (int d = 0; d < head_dim; ++d) {  // column
                        float tile_pv_d = 0.0f;
                        for (int c = 0; c < visible_kv_rows; ++c) {  // row
                            tile_pv_d += scores[c] * shared_v[c * head_dim + d];
                        }
                    }

                    const size_t row_idx = head_row_offset + q_pos;
                    const size_t out_base = row_idx * head_dim;
                    const bool first_tile = kv_start == 0;

                    float new_m = tile_m;
                    float new_l = tile_l;
                    float old_mass = 0.0f;
                    float tile_scale = 1.0f;

                    if (!first_tile) {
                        const float old_m = row_max[row_idx];
                        const float old_l = row_sum[row_idx];

                        new_m = fmaxf(old_m, tile_m);
                        old_mass = old_l * expf(old_m - new_m);
                        tile_scale = expf(tile_m - new_m);
                        new_l = old_mass + tile_scale * tile_l;
                    }

                    for (int d = 0; d < head_dim; ++d) {
                        float tile_pv_d = 0.0f;
                        for (int c = 0; c < visible_kv_rows; ++c) {
                            tile_pv_d += scores[c] * shared_v[c * head_dim + d];
                        }

                        const size_t out_idx = out_base + d;
                        float numerator = tile_scale * tile_pv_d;
                        if (!first_tile) {
                            numerator += old_mass * output[out_idx];
                        }
                        output[out_idx] = numerator / new_l;
                    }

                    row_max[row_idx] = new_m;
                    row_sum[row_idx] = new_l;
                }
            }
            __syncthreads();
            q_start += q_rows;
        }
        __syncthreads();
        kv_start += kv_rows;
    }
}

void launch_flash_attention_v0(
    const float* q, const float* k, const float* v, float* output,
    int batch_size, int head_num, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
) {
    constexpr int BLOCK_Q{16};
    constexpr int BLOCK_K{32};
    constexpr int THREADS_PER_BLOCK{4 * WARP_SIZE};

    const dim3 grid{static_cast<unsigned int>(batch_size * head_num)};
    const dim3 block{THREADS_PER_BLOCK};
    const size_t shared_bytes = static_cast<size_t>(2 * BLOCK_K + BLOCK_Q) * head_dim * sizeof(float);

    const size_t num_rows = static_cast<size_t>(batch_size) * head_num * seq_len;

    void* workspace = nullptr;
    cudaError_t status =
        cudaMallocAsync(&workspace, 2 * num_rows * sizeof(float), stream);
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }

    auto* row_max = static_cast<float*>(workspace);
    float* row_sum = row_max + num_rows;

    flash_attention_v0<BLOCK_Q, BLOCK_K>
        <<<grid, block, shared_bytes, stream>>>(
            q, k, v, output, row_max, row_sum, seq_len, head_dim, causal);

    const cudaError_t launch_status = cudaGetLastError();
    const cudaError_t free_status = cudaFreeAsync(workspace, stream);
    status = launch_status != cudaSuccess ? launch_status : free_status;
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

#ifdef FLASH_ATTENTION_STANDALONE

namespace {

bool test_flash_attention(int batch, int heads, int seq_len, bool causal, cudaStream_t stream = nullptr) {
    const size_t count = static_cast<size_t>(batch) * heads * seq_len * FA_HEAD_DIM;
    const size_t bytes = count * sizeof(float);
    printf("\nB=%d H=%d N=%d D=%d causal=%s stream=%s\n", batch, heads, seq_len, FA_HEAD_DIM,
        causal ? "true" : "false", stream ? "non-blocking" : "default");
    fflush(stdout);

    std::vector<float> q(count), k(count), v(count), output(count), reference(count);
    srand48(42);
    random_tensor(q.data(), count);
    random_tensor(k.data(), count);
    random_tensor(v.data(), count);
    flash_attention_cpu(q.data(), k.data(), v.data(), reference.data(),
        batch, heads, seq_len, FA_HEAD_DIM, causal);

    float* data = nullptr;
    CUDA_CHECK(cudaMalloc(&data, 4 * bytes));
    const std::unique_ptr<float, decltype(&cudaFree)> device_data(data, cudaFree);
    float* d_q = device_data.get();
    float* d_k = d_q + count;
    float* d_v = d_k + count;
    float* d_output = d_v + count;
    CUDA_CHECK(cudaMemcpyAsync(d_q, q.data(), bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_k, k.data(), bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_v, v.data(), bytes, cudaMemcpyHostToDevice, stream));
    // All-one FP32 bit patterns are NaNs and expose missing output writes.
    CUDA_CHECK(cudaMemsetAsync(d_output, 0xff, bytes, stream));

    launch_flash_attention_v0(d_q, d_k, d_v, d_output, batch, heads, seq_len, FA_HEAD_DIM, causal, stream);
    CUDA_CHECK(cudaMemcpyAsync(output.data(), d_output, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return flash_attention_cmp(output.data(), reference.data(), count);
}

}  // namespace

int main() {
    constexpr struct {
        int batch;
        int heads;
        int seq_len;
    } shapes[] = {
        {FA_BATCH_SIZE, FA_HEAD_NUM, FA_SEQ_LEN},
        {FA_BATCH_SIZE, FA_HEAD_NUM, 67},
        {2, 3, 67},
    };

    cudaStream_t stream = nullptr;
    int result = EXIT_FAILURE;
    try {
        for (const auto& [batch, heads, seq_len] : shapes) {
            for (bool causal : {false, true}) {
                if (!test_flash_attention(batch, heads, seq_len, causal)) {
                    return EXIT_FAILURE;
                }
            }
        }

        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        if (test_flash_attention(2, 3, 67, true, stream)) {
            result = EXIT_SUCCESS;
        }
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
    }

    if (stream) {
        const cudaError_t status = cudaStreamDestroy(stream);
        if (status != cudaSuccess) {
            fprintf(stderr, "cudaStreamDestroy: %s\n", cudaGetErrorString(status));
            result = EXIT_FAILURE;
        }
    }
    return result;
}

#endif
