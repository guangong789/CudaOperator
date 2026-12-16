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

默认配置全部算子。以下命令在独立目录中只构建 Flash Attention。

```bash
cmake -S . -B out/build-fa -DCMAKE_BUILD_TYPE=Release -DCUDA_OPERATOR_MODULE=flash_attention
cmake --build out/build-fa --target bm_flash_attention
```

全量构建示例将产物放在 `build/`，以下是各模块的 benchmark 入口。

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

包含 v0–v2 的 FP32 Flash Attention forward。v0 使用分块与在线 Softmax，v1 引入 Subwarp 协作与 Q 的 XOR Swizzle，v2 改为每个 CTA 负责一个 Q Tile，并在 CTA 内持续更新在线状态。三版均支持 causal、non-causal 和不规则 sequence length，输入布局为 `[batch, head, sequence, head_dim]`。

Benchmark 默认使用 `head_dim=64`。v2 针对这一维度特化，其他受支持的维度回退到 v1。数学推导、执行模型和性能对照见 [READ_FLASH_ATTENTION](flash_attention/READ_FLASH_ATTENTION.md)。

### PyTorch 集成（M03–M06）

[PyTorch Extension](integrations/pytorch/) 仅支持同形、同卡、连续的 FP32 `[B,H,N,64]` 输入和无梯度 forward。已验证环境为 WSL2 Ubuntu 22.04、RTX 3060 Laptop、Python 3.10、PyTorch 2.6.0+cu124、CUDA Toolkit 12.4、G++ 13 和 Ninja。需有可用的 NVIDIA 驱动、Python 开发头文件、`venv`，且 `nvcc`、`c++`、`ninja` 在 PATH 中。[加载器](integrations/pytorch/load_extension.py) 固定目标架构为 SM86，使用 Ninja JIT 独立构建，无需先运行 CMake。

在仓库根目录运行。前两行仅用于首次创建环境，已有对应环境时直接运行验证脚本。

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv/bin/python integrations/pytorch/verify.py
.venv/bin/python integrations/pytorch/correctness.py
.venv/bin/python integrations/pytorch/compiler_validation.py
```

首个脚本编译并验证 Direct Binding、Dispatcher 和非默认 Stream。后两个脚本分别检查数值正确性和 Fake Tensor、FX、Eager、Inductor 及动态形状。扩展与验证结果写入 `out/integrations/pytorch/`。编译验证依赖该版本 PyTorch 的内部接口及 Triton。

可选的 Benchmark 需要 `nvidia-smi`，Host 测试还读取 Linux 的 `/proc/cpuinfo`。`device_benchmark.py` 另需在固定目录构建 Native 基线并导出编译命令。

```bash
d=out/integrations/pytorch/m05d/native
cmake -S . -B "$d" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUDA_OPERATOR_MODULE=flash_attention \
    -DCMAKE_CUDA_FLAGS_RELEASE="-O2 -DNDEBUG" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$d" --target bm_flash_attention
```

## Decoder-only Transformer（M07.1）

[DecoderModel](integrations/inference/model.py) 实现完整的 Llama 风格前向计算。默认由 Token Embedding、4 层 Pre-RMSNorm Decoder（因果 MHA、RoPE、SwiGLU 和残差连接）、Final RMSNorm 和共享 Embedding 权重的 LM Head 组成。`last_token_only=True` 在 LM Head 前选取最后一个位置。

模型随机初始化并冻结参数，仅支持 FP32、无状态、等长无填充的整段前向计算。验证范围限于计算结构与数值语义，不评估语言生成质量，也不提供 KV Cache、生成循环或完整推理运行时。

[三种 Attention 后端](integrations/inference/backends.py) 由调用者显式指定。`ReferenceAttention` 使用显式矩阵运算，`SDPAAttention` 调用 PyTorch SDPA，两者均支持 CPU 和 CUDA。`NativeAttention` 要求 CUDA 和 `head_dim=64`，首次调用时通过上述扩展加载 Flash Attention V2。

[模型验证](integrations/inference/validate_model.py) 使用相同权重的独立 CPU FP64 实现核对完整及末位 logits，并检查因果前缀不变性。使用上述 PyTorch 环境，在仓库根目录运行以下命令。CPU 验证无需加载 CUDA 扩展，将 `device=cpu` 改为 `device=cuda` 后再运行一次可覆盖 Native 后端。

```bash
device=cpu
.venv/bin/python -B -m integrations.inference.validate_primitives --device "$device"
.venv/bin/python -B -m integrations.inference.validate_attention --device "$device"
.venv/bin/python -B -m integrations.inference.validate_model --device "$device"
```

## 验证

完成构建后，在有兼容 NVIDIA GPU 的机器上运行四个模块的 CPU 对拍。

```bash
ctest --test-dir build --output-on-failure
```

- **Reduce** 的 v0–v7 和 `cub` 逐 block 对拍部分和，覆盖单元素、block 边界和补零边界。v4、v7 与 `cub` 还覆盖历史大尺寸，包括 `32M±1` 和 `64M`。
- **SGEMM** 的 v0–v5 覆盖单元素、对齐、多维尾块、skinny K 和长 K 矩形。v5 还覆盖历史的大 K、Transformer 和不规则尺寸。
- **Softmax** 的 v0–v5 覆盖随机、常数、大幅度 logits 和逐行偏移的尖峰。公共形状包含 `4096×1024` 和 `8×128`，v4/v5 另测 `8×132` 的向量尾块。
- **Flash Attention** 的 v0–v2 覆盖两种 mask 模式、Q/KV tile 边界、`D=63/64/128`、多 batch 多 head、非默认 stream，以及跨 KV tile 更新最大 logit 的情形。v2 还验证原生 D64 路径、回退和启动参数边界。

单模块脚本会构建对应的测试程序，再由 CTest 运行该版本的全部用例并显示逐项对拍结果。

```bash
./reduce/test_reduce.sh --version v4
./sgemm/test_sgemm.sh --version v5
./softmax/test_softmax.sh --version v5
./flash_attention/test_flash_attention.sh --version v2
ctest --test-dir build -N -L '^sgemm[.]v5$'
```

省略 `--version` 会运行该模块的全部版本。脚本默认使用仓库根目录下已配置好的 `build/`，也可以传入其他构建目录。配置时传入 `-DBUILD_TESTING=OFF` 可跳过 CTest 用例和检查 target。

手动触发 GitHub Actions 的 **CUDA correctness** 工作流时，可以选择 `module` 和 `version`。工作流按所选模块配置 CMake，再调用相同的测试脚本。默认 runner 标签为 `cuda-gpu`，可通过仓库变量 `CUDA_TEST_RUNNER` 指定其他标签。runner 需具备 CUDA 编译工具链和兼容 GPU，构建架构可通过 `CUDA_TEST_ARCHITECTURES` 指定。

性能数据记录于 WSL2 上的 Ubuntu，使用 CUDA Toolkit 12.4 和 RTX 3060 Laptop GPU（`sm_86`）。输入规模见各算子文档。

## 当前限制

- Flash Attention 当前实现 FP32 forward，`head_dim` 受每个 block 的动态 shared memory 容量限制。
- Reduce、SGEMM 和 Softmax 的部分版本使用编译期固定的输入规模。
- 当前接口未包含跨 GPU 通信和分布式执行。
