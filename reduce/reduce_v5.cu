#include <reduce_global.cuh>

// UNROLL LAST WARP

template <int TPB>
__global__ void reduce(float* d_input, float* d_output) {
    __shared__ float shared[TPB];
    int tid = threadIdx.x;
    int index = blockIdx.x * NUM_PER_THREAD * blockDim.x + 4 * tid;

    float4 reg0 = FETCH_FLOAT4(d_input + index);
    float4 reg1 = FETCH_FLOAT4(d_input + index + 4 * blockDim.x);

    float sum = 0.0f;
    sum += reg0.x + reg0.y + reg0.z + reg0.w;
    sum += reg1.x + reg1.y + reg1.z + reg1.w;

    shared[tid] = sum;
    __syncthreads();

    #pragma unroll
    for (int i = blockDim.x / 2; i > 32; i >>= 1) {
        if (tid < i) {
            shared[tid] += shared[tid + i];
        }
        __syncthreads();
    }

    if (tid < 32) {
        reduce_shared_last_warp(shared, tid);
    }

    if (tid == 0) {
        d_output[blockIdx.x] = shared[0];
    }
}

void launch_reduce_v5(float* d_input, float* d_output, int tpb)  {
    int block_num = N_PADDED / (NUM_PER_THREAD * tpb);

    dim3 grid(block_num);
    dim3 block(tpb);

    reduce<THREAD_PER_BLOCK><<<grid, block>>>(d_input, d_output);
}
