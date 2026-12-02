#include <reduce_global.cuh>

// BASELINE

__global__ void reduce(float* d_input, float* d_output) {
    int tx  = threadIdx.x;
    int tid = blockIdx.x * blockDim.x + tx;

    #pragma unroll
    for (int stride = 1; stride < blockDim.x; stride <<= 1) {
        if (tx % (2 * stride) == 0) {
            d_input[tid] += d_input[tid + stride];
        }
        __syncthreads();
    }

    if (tx == 0) {
        d_output[blockIdx.x] = d_input[tid];
    }
}

void launch_reduce_v0(float* d_input, float* d_output, int tpb) {
    int block_num = N_PADDED / tpb;

    dim3 grid(block_num);
    dim3 block(tpb);

    reduce<<<grid, block>>>(d_input, d_output);
}
