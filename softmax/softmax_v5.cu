#include <softmax_global.cuh>

// online softmax

template<int WARPS_PER_BLOCK>
__global__ void softmax_v5(float* input, float* output) {
    const int tid = threadIdx.x;  // [0, 127]
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    
    // thread online
    float thread_max = -FLT_MAX;
    float thread_sum = 0.0f;
    Pair state = {thread_max, thread_sum};
    #pragma unroll
    for (int col = lane_id * 4; col < N; col += 32 * 4) {
        float4 f4 = FETCH_FLOAT4(input[row * N + col]);
        Pair p0 = {f4.x, 1.0f};
        Pair p1 = {f4.y, 1.0f};
        Pair p2 = {f4.z, 1.0f};
        Pair p3 = {f4.w, 1.0f};
        Pair p01 = merge(p0, p1);
        Pair p23 = merge(p2, p3);

        Pair p = merge(p01, p23);
        state = merge(state, p);
    }
    // warp-row online
    thread_max = state.m;
    thread_sum = state.s;
    Pair out = warpReduceOnline(thread_max, thread_sum);
    // boardcast
    float row_max = __shfl_sync(0xffffffff, out.m, 0);
    float row_sum = __shfl_sync(0xffffffff, out.s, 0);
    // normalize
    #pragma unroll
    for (int col = lane_id * 4; col < N; col += 32 * 4) {
        float4 f4 = FETCH_FLOAT4(input[row * N + col]);
        float4 exp4 = {expf(f4.x - row_max), expf(f4.y - row_max), expf(f4.z - row_max), expf(f4.w - row_max)};
        FETCH_FLOAT4(output[row * N + col]) = {exp4.x / row_sum, exp4.y / row_sum, exp4.z / row_sum, exp4.w / row_sum};
    }
}

void launch_softmax_v5(float* input, float* output) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int THREAD_PER_BLOCK =  WARPS_PER_BLOCK * 32;
    dim3 block{THREAD_PER_BLOCK};
    dim3 grid{M / WARPS_PER_BLOCK};

    softmax_v5<WARPS_PER_BLOCK><<<grid, block>>>(input, output);
}
