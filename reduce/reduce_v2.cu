#include <reduce_global.cuh>

// DIVERGENCE BRANCH

template <int TPB>
__global__ void reduce(float* d_input, float* d_output) {
    __shared__ float shared[TPB];

    int tx = threadIdx.x;
    int tid = blockIdx.x * blockDim.x + tx;
    shared[tx] = d_input[tid];
    __syncthreads();

    #pragma unroll
    for (int i = 1; i < blockDim.x; i <<= 1) {
        if (tx < blockDim.x / (2 * i)) {
            int source = tx * 2 * i;
            shared[source] += shared[source + i];
        }
        __syncthreads();
    }

    if (tx == 0) {
        d_output[blockIdx.x] = shared[tx];
    }
}

void launch_reduce_v2(float* d_input, float* d_output, int tpb) {
    int block_num = N_PADDED / tpb;

    dim3 grid(block_num);
    dim3 block(tpb);

    reduce<THREAD_PER_BLOCK><<<grid, block>>>(d_input, d_output);
}
