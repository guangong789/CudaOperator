#pragma once

// FP32 C = A * B on row-major device matrices, with M, K, and N set by the
// build target. Let K_PAD and N_PAD be K and N rounded up to multiples of 8.
// A, B, and C have row strides K_PAD, N_PAD, and N_PAD respectively, and
// require M * K_PAD, K * N_PAD, and M * N_PAD floats of backing storage.
// C must be separate from A and B. Only the logical M-by-N region is written.
// v3-v5 require 16-byte alignment for all three buffer addresses.
// Launches enqueue on the default CUDA stream. Callers handle completion.
void launch_sgemm_v0(float* a, float* b, float* c);
void launch_sgemm_v1(float* a, float* b, float* c);
void launch_sgemm_v2(float* a, float* b, float* c);
void launch_sgemm_v3(float* a, float* b, float* c);
void launch_sgemm_v4(float* a, float* b, float* c);
void launch_sgemm_v5(float* a, float* b, float* c);
