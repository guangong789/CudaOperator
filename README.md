# CUDA Operator

本项目使用 CUDA C++ 实现 Reduce、SGEMM、Softmax 和 Flash Attention 算子，并记录各版本的并行划分、访存方式和性能变化。算子使用 CPU、CUB 或 cuBLAS 作为对照，使用 CUDA Event 进行性能测试，并使用 Nsight Compute 分析内存吞吐、warp stall、occupancy 和指令调度。

## 技术范围

- 开发语言：C++23、CUDA C++20
- 构建工具：CMake 4.0 或更高版本、CUDA Toolkit
- 优化方法：线程与数据分块、合并访存、`float4` 向量化、shared memory、register tiling、warp shuffle、double buffering 和 online softmax
- 性能分析：CUDA Event、Nsight Compute、Roofline、memory workload、scheduler 和 occupancy
- 对照实现：CPU、CUB、cuBLAS

## 构建

工程默认将目标 GPU 架构设为 `sm_86`。在其他架构上构建时，需要修改根目录 `CMakeLists.txt` 中的 `CMAKE_CUDA_ARCHITECTURES`。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

构建产物位于 `build/`。以下程序用于运行主要 benchmark：

```bash
./build/bm_reduce
./build/bm_sgemm
./build/bm_softmax
./build/bm_flash_attention
```

## Reduce

![alt text](assets/image.png)  

包含 v0-v7 和 CUB reference，依次分析非合并访存、线程束分化、shared-memory bank conflict、`float4` 向量化、循环展开和 warp shuffle。测试规模为 `N = 67,108,864`；向量化版本记录的显存吞吐为 320 GB/s。

实现与分析见 [READ_REDUCE](reduce/READ_REDUCE.md)。

## SGEMM

![alt text](assets/image-1.png)  

包含 v0-v5 和 cuBLAS reference，覆盖 shared-memory tiling、单线程多数据映射、register tiling、向量化访存、矩阵转置实验和 double buffering。`4096 x 4096 x 4096` 测试中，v5 记录为 6310.79 GFLOPS，对应同配置 cuBLAS FP32 性能的 95.9%。

实现与分析见 [READ_SGEMM](sgemm/READ_SGEMM.md)。

## Softmax

![alt text](assets/image-2.png)  

包含 v0-v5，覆盖 shared-memory reduction、warp shuffle、`float4` 向量化、warp-level reduction、warp-per-row 和 online softmax。`M = 4096, N = 1024` 测试中，v2 与 v3 记录为 0.1099 ms，对应约 305 GB/s 的有效带宽。

实现与分析见 [READ_SOFTMAX](softmax/READ_SOFTMAX.md)。

## Flash Attention

项目实现 FP32 Flash Attention forward kernel，输入布局为 `[batch, head, sequence, head_dim]`。Kernel 使用 tiled Q/K/V 和 online softmax，不生成完整的 attention score 矩阵，支持 causal、non-causal 和不规则 sequence length。

当前实现固定支持 `head_dim = 64`。算法、内存布局和状态合并方式见 [READ_FLASH_ATTENTION](flash_attention/READ_FLASH_ATTENTION.md)。

## 验证

完成上述构建后，从仓库根目录运行 Flash Attention 的独立正确性验证程序。

```bash
./build/flash_attention_v0
```

程序使用 `B=1, H=2, N=256, D=64` 的输入，分别将 non-causal 和 causal 的 CUDA 输出与 CPU reference 比较。两种模式均通过时，程序返回退出码 `0`。

性能数据记录于 WSL2 上的 Ubuntu，使用 CUDA Toolkit 12.4 和 RTX 3060 Laptop GPU（`sm_86`）。输入规模见各算子文档。

## 当前限制

- Flash Attention 仅实现 FP32 forward，固定 `head_dim = 64`。
- Reduce、SGEMM 和 Softmax 的部分版本使用编译期固定的输入规模。
- 当前接口未包含跨 GPU 通信和分布式执行。
