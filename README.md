# CUDA Operator

本项目使用 CUDA C++ 实现 Reduce、SGEMM、Softmax 和 Flash Attention 算子，并记录各版本的并行划分、访存方式和性能变化。算子使用 CPU、CUB 或 cuBLAS 作为对照，使用 CUDA Event 进行性能测试，并使用 Nsight Compute 分析内存吞吐、warp stall、occupancy 和指令调度。

## 技术范围

- 开发语言：C++23、CUDA C++20
- 构建工具：CMake 4.0 或更高版本、CUDA Toolkit
- 优化方法：线程与数据分块、合并访存、`float4` 向量化、shared memory、register tiling、warp shuffle、double buffering 和 online softmax
- 性能分析：CUDA Event、Nsight Compute、Roofline、memory workload、scheduler 和 occupancy
- 对照实现：CPU、CUB、cuBLAS

## 构建

新构建目录默认使用 `sm_86`。可以在配置时传入 `-DCMAKE_CUDA_ARCHITECTURES=86` 或其他目标架构号。已有构建目录沿用缓存的架构设置。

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

v0 基准实现 FP32 Flash Attention forward，输入布局为 `[batch, head, sequence, head_dim]`。Kernel 使用 tiled Q/K/V 和 online softmax，支持 causal、non-causal 和不规则 sequence length。

正确性测试覆盖 `head_dim = 63/64/128`，benchmark 使用 `head_dim = 64`。算法、内存布局和状态合并方式见 [READ_FLASH_ATTENTION](flash_attention/READ_FLASH_ATTENTION.md)。

## 验证

完成构建后，在有兼容 NVIDIA GPU 的机器上运行四个模块的 CPU 对拍。

```bash
ctest --test-dir build --output-on-failure
```

- **Reduce** 的 v0–v7 和 `cub` 逐 block 对拍部分和，覆盖单元素、block 边界和补零边界。v4、v7 与 `cub` 还覆盖历史大尺寸，包括 `32M±1` 和 `64M`。
- **SGEMM** 的 v0–v5 覆盖单元素、对齐、多维尾块、skinny K 和长 K 矩形。v5 还覆盖历史的大 K、Transformer 和不规则尺寸。
- **Softmax** 的 v0–v5 覆盖随机、常数、大幅度 logits 和逐行偏移的尖峰。公共形状包含 `4096×1024` 和 `8×128`，v4/v5 另测 `8×132` 的向量尾块。
- **Flash Attention** 的 v0 覆盖两种 mask 模式、Q/KV tile 边界、`D=63/64/128`、多 batch 多 head、非默认 stream，以及跨 KV tile 更新最大 logit 的情形。

单模块脚本会构建对应的测试程序，再由 CTest 运行该版本的全部用例并显示逐项对拍结果。

```bash
./reduce/test_reduce.sh --version v4
./sgemm/test_sgemm.sh --version v5
./softmax/test_softmax.sh --version v5
./flash_attention/test_flash_attention.sh --version v0
ctest --test-dir build -N -L '^sgemm[.]v5$'
```

省略 `--version` 会运行该模块的全部版本。脚本默认使用仓库根目录下已配置好的 `build/`，也可以传入其他构建目录。配置时传入 `-DBUILD_TESTING=OFF` 可只构建常规算子和 benchmark。

GitHub Actions 的 **CUDA correctness** 工作流可以手动选择 `module` 和 `version`，并调用相同的脚本。它使用标签为 `cuda-gpu` 的 runner，也可以通过仓库变量 `CUDA_TEST_RUNNER` 指定其他 runner 标签。runner 需具备 CUDA 编译工具链和兼容 GPU，构建架构可通过 `CUDA_TEST_ARCHITECTURES` 指定。

性能数据记录于 WSL2 上的 Ubuntu，使用 CUDA Toolkit 12.4 和 RTX 3060 Laptop GPU（`sm_86`）。输入规模见各算子文档。

## 当前限制

- Flash Attention 当前实现 FP32 forward，`head_dim` 受每个 block 的动态 shared memory 容量限制。
- Reduce、SGEMM 和 Softmax 的部分版本使用编译期固定的输入规模。
- 当前接口未包含跨 GPU 通信和分布式执行。
