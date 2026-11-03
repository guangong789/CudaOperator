#pragma once

// FP32 行主序 C=A*B，使用默认 stream；A/B/C 由调用方提供不同的设备内存分配。
// M/N 为 64 的正整数倍，K 为 16 的正整数倍。
// 基地址和物理行跨度均需按 16 字节对齐；lda>=K，ldb/ldc>=N，跨度单位为 float。
// M/64 不能超过 CUDA grid.y 的上限 65535。
// 参数不符合要求时，在提交 Kernel 前抛出 std::invalid_argument。
// 需要以 sm_80+ 为编译目标，并在兼容的 GPU 上运行。
void launch_sgemm_ampere(const float* a, const float* b, float* c,
    int m, int k, int n, int lda, int ldb, int ldc);

// 两级存储的拷贝/计算流水线，参数与架构要求和单缓冲版本相同。
void launch_sgemm_ampere_double_buffer(const float* a, const float* b, float* c,
    int m, int k, int n, int lda, int ldb, int ldc);
