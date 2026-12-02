#pragma once

#include <cuda_runtime.h>

#include <sgemm_api.cuh>

#define FETCH_FLOAT4(pointer) (reinterpret_cast<float4 *>(&(pointer))[0])

// MATRIX
// constexpr int M{1025};
// constexpr int K{1026};
// constexpr int N{1027};

#if defined(SGEMM_TEST_M) || defined(SGEMM_TEST_K) || defined(SGEMM_TEST_N)
#if !defined(SGEMM_TEST_M) || !defined(SGEMM_TEST_K) || !defined(SGEMM_TEST_N)
#error "SGEMM correctness targets must define all three dimensions"
#endif
constexpr int M{SGEMM_TEST_M};
constexpr int K{SGEMM_TEST_K};
constexpr int N{SGEMM_TEST_N};
static_assert(M > 0 && K > 0 && N > 0);
#else
constexpr int M{4096};
constexpr int K{4096};
constexpr int N{4096};
#endif

constexpr int K_PAD = ((K + 7) / 8) * 8;
constexpr int N_PAD = ((N + 7) / 8) * 8;

#define A(i,j) a[(i)*K_PAD + (j)]
#define B(i,j) b[(i)*N_PAD + (j)]
#define C(i,j) c[(i)*N_PAD + (j)]
