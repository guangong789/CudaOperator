#pragma once

// FP32 softmax over the columns of each row. Input and output are contiguous
// row-major device buffers of M * N floats, with M and N set by the build target.
// Launches enqueue on the default CUDA stream. Callers handle completion.

// v0-v1 require a power-of-two N that fits in one thread block. v1 requires N >= 32.
void launch_softmax_v0(float* input, float* output);
void launch_softmax_v1(float* input, float* output);

// v2-v3 require 16-byte-aligned buffers and N divisible by 128. N / 4 threads
// must fit in one block, and v2 also requires N to be a power of two.
void launch_softmax_v2(float* input, float* output);
void launch_softmax_v3(float* input, float* output);

// v4-v5 require 16-byte-aligned buffers and both M and N divisible by 4.
void launch_softmax_v4(float* input, float* output);
void launch_softmax_v5(float* input, float* output);
