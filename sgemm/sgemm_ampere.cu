#include "sgemm_ampere.cuh"
#include <cudaHelper/cuda_check.cuh>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "sgemm_ampere requires sm_80 or newer for cp.async"
#endif

namespace {

// 输出 Tile 为 64x64，K Tile 为 16；16x16 个线程，每线程计算 4x4 个输出。
// A/B 保持行主序，每次拷贝连续且按 16 字节对齐的数据。
__device__ __forceinline__ void copy_16(void* shared_dst, const float* global_src) {
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(shared_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
        :: "r"(address), "l"(global_src) : "memory");
}

__global__ void sgemm_ampere_kernel(const float* a, const float* b, float* c,
    int k, int lda, int ldb, int ldc) {
    __shared__ __align__(16) float tile_a[64][16];
    __shared__ __align__(16) float tile_b[16][64];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int block_row = blockIdx.y * 64, block_col = blockIdx.x * 64;
    float acc[4][4] = {};

    // Launcher 已检查完整 Tile 和对齐条件，这里不处理尾块，
    // 也不形成超出矩阵范围的源指针。
    for (int start = 0; start < k; start += 16) {
        const int ar = tid / 4, ac = (tid % 4) * 4;
        const int br = tid / 16, bc = (tid % 16) * 4;
        copy_16(&tile_a[ar][ac], a + static_cast<size_t>(block_row + ar) * lda + start + ac);
        copy_16(&tile_b[br][bc], b + static_cast<size_t>(start + br) * ldb + block_col + bc);
        // 完成等待只作用于发起拷贝的线程；先等待，再做 CTA 同步，
        // 保证所有生产者的拷贝完成后，其他线程才读取这些数据。
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        #pragma unroll
        for (int inner = 0; inner < 16; ++inner) {
            float ra[4], rb[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ra[i] = tile_a[ty * 4 + i][inner];
                rb[i] = tile_b[inner][tx * 4 + i];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += ra[i] * rb[j];
            }
        }
        // 所有消费者读完当前 Tile 后，下一轮才能覆盖这块 Shared Memory。
        // 单缓冲版本不刻意安排相邻 K Tile 之间的拷贝与计算重叠。
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float* row = c + static_cast<size_t>(block_row + ty * 4 + i) * ldc + block_col + tx * 4;
        *reinterpret_cast<float4*>(row) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
}

// 沿用单缓冲的 Tile 和线程映射，A/B 各使用两个独立的 Shared Memory stage。
// 每线程最多有一个未完成的拷贝 group；下一 Tile 的拷贝有机会在当前 Tile
// 读取 Shared Memory、执行 FMA 时推进，这里只使用两级存储。
__global__ void sgemm_ampere_double_buffer_kernel(const float* a, const float* b, float* c,
    int k, int lda, int ldb, int ldc) {
    __shared__ __align__(16) float tile_a[2][64][16];
    __shared__ __align__(16) float tile_b[2][16][64];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int block_row = blockIdx.y * 64, block_col = blockIdx.x * 64;
    const int ar = tid / 4, ac = (tid % 4) * 4;
    const int br = tid / 16, bc = (tid % 16) * 4;
    float acc[4][4] = {};

    // 沿用原来的对齐限制，因此 K>=16。先完成所有生产者的首个 Tile 拷贝，
    // 再允许线程读取其他线程写入的数据。
    copy_16(&tile_a[0][ar][ac], a + static_cast<size_t>(block_row + ar) * lda + ac);
    copy_16(&tile_b[0][br][bc], b + static_cast<size_t>(br) * ldb + block_col + bc);
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    int current = 0;
    for (int start = 0; start < k; start += 16) {
        const int next = current ^ 1;
        const bool has_next = start + 16 < k; // 整个 CTA 的判断结果一致。
        if (has_next) {
            // 备用 stage 最初未被使用，之后由上一轮计算后的 CTA Barrier 释放。
            // 最后一个 Tile 不再预取下一块。
            copy_16(&tile_a[next][ar][ac], a + static_cast<size_t>(block_row + ar) * lda + start + 16 + ac);
            copy_16(&tile_b[next][br][bc], b + static_cast<size_t>(start + 16 + br) * ldb + block_col + bc);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        #pragma unroll
        for (int inner = 0; inner < 16; ++inner) {
            float ra[4], rb[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ra[i] = tile_a[current][ty * 4 + i][inner];
                rb[i] = tile_b[current][inner][tx * 4 + i];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += ra[i] * rb[j];
            }
        }
        // wait 只等待本线程发起的下一 Tile 拷贝。随后的 CTA Barrier 同时保证：
        // 所有生产者已完成下一 Tile 的拷贝，所有 warp 也已读完当前 stage。
        // 之后才能消费下一 stage、复用旧 stage。最后一轮没有提交新 group，
        // 因而不需要额外的异步完成等待。
        if (has_next) asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        current = next;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float* row = c + static_cast<size_t>(block_row + ty * 4 + i) * ldc + block_col + tx * 4;
        *reinterpret_cast<float4*>(row) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
}

}  // 匿名命名空间

void launch_sgemm_ampere(const float* a, const float* b, float* c,
    int m, int k, int n, int lda, int ldb, int ldc) {
    if (m <= 0 || n <= 0 || k <= 0 || m % 64 || n % 64 || k % 16) {
        throw std::invalid_argument("sgemm_ampere requires M/N positive multiples of 64 and K a positive multiple of 16");
    }
    if (lda < k || ldb < n || ldc < n || lda % 4 || ldb % 4 || ldc % 4) {
        throw std::invalid_argument("sgemm_ampere requires lda>=K, ldb/ldc>=N and strides divisible by 4 floats");
    }
    if (!a || !b || !c || reinterpret_cast<uintptr_t>(a) % 16
        || reinterpret_cast<uintptr_t>(b) % 16 || reinterpret_cast<uintptr_t>(c) % 16) {
        throw std::invalid_argument("sgemm_ampere requires non-null, 16-byte-aligned device pointers");
    }
    if (m / 64 > 65535) throw std::invalid_argument("sgemm_ampere grid.y exceeds 65535");
    sgemm_ampere_kernel<<<dim3(n / 64, m / 64), dim3(16, 16)>>>(a, b, c, k, lda, ldb, ldc);
    CUDA_CHECK(cudaGetLastError());
}

void launch_sgemm_ampere_double_buffer(const float* a, const float* b, float* c,
    int m, int k, int n, int lda, int ldb, int ldc) {
    // 沿用单缓冲版本的尺寸、对齐要求和 grid 范围限制。
    if (m <= 0 || n <= 0 || k <= 0 || m % 64 || n % 64 || k % 16) {
        throw std::invalid_argument("sgemm_ampere_double_buffer requires M/N positive multiples of 64 and K a positive multiple of 16");
    }
    if (lda < k || ldb < n || ldc < n || lda % 4 || ldb % 4 || ldc % 4) {
        throw std::invalid_argument("sgemm_ampere_double_buffer requires lda>=K, ldb/ldc>=N and strides divisible by 4 floats");
    }
    if (!a || !b || !c || reinterpret_cast<uintptr_t>(a) % 16
        || reinterpret_cast<uintptr_t>(b) % 16 || reinterpret_cast<uintptr_t>(c) % 16) {
        throw std::invalid_argument("sgemm_ampere_double_buffer requires non-null, 16-byte-aligned device pointers");
    }
    if (m / 64 > 65535) throw std::invalid_argument("sgemm_ampere_double_buffer grid.y exceeds 65535");
    sgemm_ampere_double_buffer_kernel<<<dim3(n / 64, m / 64), dim3(16, 16)>>>(a, b, c, k, lda, ldb, ldc);
    CUDA_CHECK(cudaGetLastError());
}
