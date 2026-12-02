#pragma once

// FP32 reduction of a contiguous device buffer into one partial sum per block.
// Use the target's N_PADDED and THREAD_PER_BLOCK for the input capacity and tpb.
// Zero-fill the input tail beyond the logical length.
// Output capacity is N_PADDED / items_per_block floats. A block covers tpb
// elements in v0-v3 and tpb * NUM_PER_THREAD elements in v4-v7 and CUB.
// v4-v7 and CUB require a 16-byte-aligned input. Keep output separate from input.
// Launches enqueue on the default CUDA stream. Callers handle completion.

// v0 uses the input as scratch and overwrites input elements.
void launch_reduce_v0(float* d_input, float* d_output, int tpb);
void launch_reduce_v1(float* d_input, float* d_output, int tpb);
void launch_reduce_v2(float* d_input, float* d_output, int tpb);
void launch_reduce_v3(float* d_input, float* d_output, int tpb);
void launch_reduce_v4(float* d_input, float* d_output, int tpb);
void launch_reduce_v5(float* d_input, float* d_output, int tpb);
void launch_reduce_v6(float* d_input, float* d_output, int tpb);
void launch_reduce_v7(float* d_input, float* d_output, int tpb);
void launch_reduce_cub(float* d_input, float* d_output, int tpb);
