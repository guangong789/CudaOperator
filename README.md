# CudaOperator

**From CUDA Kernels to Stateful Transformer Inference**

CudaOperator 是一个 GPU Systems Engineering 项目。从 CUDA C++ 手写的归约、矩阵乘法和 Attention 出发，通过 PyTorch Dispatcher 将自定义算子接入有状态的 Transformer 推理引擎，再沿 GPU 时间线追踪优化对完整请求的影响。

| 研究问题 | 工程入口 |
|---|---|
| How do we optimize a GPU kernel? | [从访存优化到 Split-KV](#kernels) |
| How do we integrate it into a real execution system? | [从 Tensor Adapter 到推理引擎](#inference) |
| How much of that optimization survives end-to-end execution? | [11.94× 加速去了哪里？](#study) |

[快速开始](#start) · [技术路线](#roadmap) · [仓库结构](#structure) · [验证与分析](#validation) · [文档索引](#docs) · [限制与展望](#limits)

**深入阅读**　[架构与使用指南](integrations/README.md) · [实验记录与复现](integrations/EXPERIMENTS.md) · [性能建模与系统研究](integrations/PERFORMANCE.md)

<a id="study"></a>

## Where Did the 11.94× Speedup Go?

在 RTX 3060 Laptop GPU 上，单 Token Decode 的有效 KV 长度为 2048。把每个 Head 的工作从单 Warp（C1）分给 32 个 KV 分区（S32），一次 FP32 Attention 从 **252.75 μs 降至 21.17 μs**，包含最后的 Merge。四层 Decoder 能省下多少时间？

![单 Warp 与 Split-KV 在算子、GPU 时间线和完整请求三个测量边界上的耗时比](integrations/assets/performance/02-speedup-propagation.svg)

*图中各行均为 C1 与 S32 的耗时中位数之比，大于 1 表示 S32 更快。以下三组独立采集，不能逐行相减来分摊开销。*

- **Native Operator**　4 个 Head，每头 64 维。普通提交下，每批 32 次调用，取 32 个 CUDA Event 批均值的中位数，得到 **11.94×**。
- **GPU Timeline**　另一次单步 Decode 采集中，同一条 Nsight Systems Trace 内的四层 Attention Active 加速 **14.14×**，按全部 Kernel 活跃区间的并集计算，整体 Kernel Active 加速 **3.84×**。首个 Kernel 开始至末个结束的跨度却从 4.85 ms 增至 5.74 ms。
- **Generation**　输入 1792 个 Token，生成 256 个。计至当前 Stream 完成，C1 与 S32 的请求延迟中位数分别为 936.51 和 980.72 ms。独立复测中 S32 仍较慢。

Attention 提前完成时，下一个投影是否已经提交？[完整研究](integrations/PERFORMANCE.md#propagation)结合提交时序、受控重叠与同步消融，分析这组长请求为何没有获得相应的端到端收益。

<a id="kernels"></a>

## CUDA Kernel Engineering

| 模块 | 优化演进 | 关键设计问题 |
|---|---|---|
| [Reduce v0–v7](reduce/) | Shared Memory、归约树重排、`float4`、展开、Warp Shuffle | 如何减少分支分化、Bank Conflict 和同步？ |
| [SGEMM v0–v5](sgemm/) | CTA 分块、Register Tiling、转置、双缓冲 | 一次加载的数据能参与多少次乘加？ |
| [Softmax v0–v5](softmax/) | Block / Warp 归约、向量化、Warp per Row、Online Softmax | 能否在遍历输入时同时更新最大值与归一化因子？ |
| [Flash Attention v0–v2](flash_attention/READ_FLASH_ATTENTION.md) | KV 分块、Subwarp 协作、XOR Swizzle、Q Tile 独占 | 如何跨 KV Tile 保留在线状态？ |
| [Cached Attention](flash_attention/flash_attention_cached.cu) | 静态存储、全局因果位置、逻辑前缀 | 如何直接读取有效历史并跳过未写入的尾部？ |
| [Single-Warp Decode](flash_attention/flash_attention_decode.cu) | 每头一个 Warp，从逐项读取到四 Token Register Tile | 如何增加独立加载与计算的机会？ |
| [Split-KV Decode](flash_attention/flash_attention_splitkv.cu) | 沿 KV 轴并行，Partial Attention 后归并 | 分区增加的并行度何时能抵消 Merge 成本？ |

### FP32 SGEMM

[v5](sgemm/sgemm_v5.cu) 采用 **128×128×8 CTA Tile**（M×N×K），每个线程计算 **8×8 Register Tile**。通过 `float4` 向量化访问，在 Shared Memory 中转置 A，交替使用两组缓冲区。边界加载和写回单独处理非整除尺寸。

| 历史输入 M×K×N | v5（GFLOP/s） | cuBLAS Pedantic FP32（GFLOP/s） | v5 / cuBLAS |
|---|---:|---:|---:|
| [4096³](sgemm/assets/image-52.png) | 6310.79 | 6577.77 | 95.9% |
| [4097×4098×4099](sgemm/assets/image-55.png) | 5940.99 | 6162.61 | 96.4% |

[历史实验](sgemm/READ_SGEMM.md)在 RTX 3060 Laptop GPU 上观察到性能波动，v3 起选取多轮峰值。百分比以表内实测 cuBLAS 吞吐为分母。[当前 Benchmark](sgemm/bm_sgemm.cu) 改用五个批次的中位数，复测时需区分统计口径。

### 从归约到 Attention

Reduce 让线程协作计算部分和。Online Softmax 在归约时同时维护最大值与指数和。Flash Attention 进一步维护未归一化的 Value 加权和，从而避免物化完整的 Attention Matrix。Split-KV 将这三项状态写入 Workspace，Merge 在统一的最大值下重新缩放并归一化。

- [Softmax 历史对照](softmax/READ_SOFTMAX.md)中，4096×1024 输入下 v2/v3 相对 v0 加速 4.47×。v5 的 Online Softmax 在该形状下更慢，但其状态可以跨 Tile 合并。
- [Square Attention 历史对照](flash_attention/READ_FLASH_ATTENTION.md)中，FP32、`[B,H,N,D]=[4,8,1024,64]`、非因果模式下，v0 → v2 的 Event 中位数从 174.10 降至 9.76 ms（17.84×）。历史 v2 源码散列与当前版本不同。该比值仅比较项目内的两个版本，[PyTorch SDPA 对照](integrations/EXPERIMENTS.md#square)另行测量。

<a id="inference"></a>

## PyTorch & Transformer Inference

### Custom CUDA Operators

[Direct Binding](integrations/pytorch/csrc/binding.cpp) 和 [Dispatcher](integrations/pytorch/csrc/registration.cpp) 共用 Square Attention 的 C++ Tensor Adapter。Adapter 校验张量，在输入设备的 PyTorch Current CUDA Stream 上调用 Native Launcher。

| `torch.ops.cudaoperator` | 执行路径 |
|---|---|
| `flash_attention` | Square Attention，支持 causal / non-causal，也可通过 Direct Binding 调用 |
| `cached_prefill` | 完整 Prompt 的因果 Attention |
| `cached_decode` | 单 Warp Register-Tiled Decode |
| `split_kv_decode` | 2–32 个分区，调用者提供独占 Workspace |

四个算子均返回独立输出。Split-KV 通过 `Tensor(a!)` 声明 Workspace 写入，Adapter 在 Eager 下显式推进普通 Workspace 的 Version Counter。专项验证覆盖 [FakeTensor、`torch.compile` 与固定地址 CUDA Graph Replay](integrations/EXPERIMENTS.md#dispatcher)。

### Decoder 与请求状态

[DecoderModel](integrations/inference/model.py) 默认包含 4 层 Pre-RMSNorm Decoder，Hidden Size 256，4 个注意力头（MHA），每头 64 维。每层使用合并 QKV 投影、Split-half RoPE、因果 Attention、SwiGLU 和残差连接。Embedding 与 LM Head 共享权重，末位模式在 LM Head 前选择最后一个位置。

| [Backend](integrations/inference/backends.py) | 全量重算 | Cached Prefill / Decode |
|---|---|---|
| `ReferenceAttention` | 显式矩阵运算 | — |
| `SDPAAttention` | PyTorch SDPA | SDPA 读取有效前缀 |
| `NativeAttention` | Flash Attention v2 | — |
| `NativeCachedAttention` | Flash Attention v2 | Native Prefill，显式选择 `c1_v2` 或 `split_kv` |

[InferenceEngine](integrations/inference/engine.py) 为每个正预算生成请求创建独立的 [RequestState](integrations/inference/runtime.py)。首次 Prefill 处理完整 Prompt，随后每次 Decode 只投影一个新 Token。Native 路径不会静默回退到 SDPA。

- **存储**　Static KV Cache 形状为 `[层数,2,1,头数,容量,头维度]`。容量决定物理跨度，逻辑长度决定可见范围。Split-KV 在预算大于 1 时预分配一块 Workspace，四层在同一 Stream 上顺序复用。
- **事务**　各层写入同一追加区间，写完本层后才能读取新增 KV。LM Head 成功提交后统一推进长度。可恢复的主机异常中止追加，未知执行异常终止请求。
- **生成**　生成的 Token 在下一步才写入 KV。输入 P 个 Token、实际生成 g ≥ 1 个时，提交长度为 `P + g - 1`。返回结果包含触发停止的 EOS。零预算跳过 Prefill。

[系统验证](integrations/EXPERIMENTS.md#system)对照同权重全量重算，2275 步末位 Logits 均在容差内，475 次 Greedy 选词全部一致。另有 200 次固定与交替容量请求的存储生命周期检查。

<a id="roadmap"></a>

## Engineering Roadmap

下图展示技术演进与实验关系。SGEMM 的分块经验用于 Attention 设计，Attention Kernel 独立实现。

```mermaid
flowchart TD
    M["CUDA Memory Optimization"] --> G["FP32 SGEMM"]
    M --> R["Parallel Reduction"]
    R --> S["Online Softmax"]
    G -.->|Tiling| F["Flash Attention"]
    S --> F
    F --> K["Cached Attention / Split-KV"]
    F --> P["PyTorch Integration"]
    K --> P
    P --> I["Stateful Transformer Inference"]
    K -->|Operator Timing| X["Cross-layer Performance Research"]
    I -->|Request Timing| X
    classDef kernel fill:#e4eef7,stroke:#547493,color:#18364e
    classDef system fill:#e3f1eb,stroke:#508173,color:#173f35
    classDef study fill:#f9ecd8,stroke:#ac7843,color:#553718
    class M,G,R,S,F,K kernel
    class P,I system
    class X study
```

<a id="structure"></a>

## Repository Structure

| 目录 | 职责 |
|---|---|
| [reduce/](reduce/) · [sgemm/](sgemm/) · [softmax/](softmax/) · [flash_attention/](flash_attention/) | Native Kernel、Launcher、独立验证与 Benchmark |
| [include/cudaHelper/](include/cudaHelper/) · [cmake/](cmake/) | CUDA 错误处理、Event Timer、采样统计与 CMake Target |
| [integrations/pytorch/](integrations/pytorch/) · [integrations/inference/](integrations/inference/) | Extension、算子注册、模型与推理引擎 |
| [integrations/testing/](integrations/testing/) · [integrations/tools/](integrations/tools/) | 共享参考实现、测量、Trace 解析与离线回放 |
| [scripts/](scripts/) · [profiling/](profiling/) | 模块测试脚本、Nsight Compute 采集与解析 |

<a id="start"></a>

## Build & Quick Start

以下命令从仓库根目录执行。已验证环境为 WSL2 Ubuntu 22.04、RTX 3060 Laptop GPU（SM86）、CUDA Toolkit 12.4 和 G++ 13。

### Native CUDA

需要 CMake ≥ 4.0、CUDA Toolkit 和兼容的 GPU。项目设置 Host C++23、CUDA C++20。下例使用 Ninja，仅配置 Flash Attention 并构建、执行 Split-KV 正确性测试，无需 PyTorch。

```bash
build=$(mktemp -d)
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=86 -DCUDA_OPERATOR_MODULE=flash_attention -DBUILD_TESTING=ON
cmake --build "$build" --target check_flash_attention_splitkv --parallel 2
```

### PyTorch Integration & Inference

先按[环境与构建](integrations/README.md#环境与构建)配置并激活 Python 环境。已验证 Python 3.10、PyTorch 2.6.0+cu124。CPU 回归无需加载扩展。

```bash
python -m integrations.inference.tests.validate_engine --device cpu
```

GPU 路径需要 Ninja、Python 开发头文件和本地 CUDA Toolkit。[Extension Loader](integrations/pytorch/load_extension.py) 通过 Ninja JIT 独立构建，目标固定 SM86，已验证使用 C++17。首次调用编译并加载，后续可复用构建缓存。

```bash
export CUDAOPERATOR_BUILD_DIR="$(mktemp -d)"
python -m integrations.pytorch.tests.verify
python -m integrations.inference.tests.validate_native_cached --output "$(mktemp -d)"
```

直接调用算子、对照缓存与全量重算、运行 Greedy Generation 的示例见[快速开始](integrations/README.md#快速开始)。

<a id="validation"></a>

## Validation & Profiling

- **正确性**　Reduce 按 Block 对照部分和，使用 CUB 作性能基线。SGEMM 对照 CPU 与 cuBLAS。Attention 使用独立 CPU FP64 参考，模型与缓存路径另做同权重全量重算和 SDPA 对照。Native 缓存算子另有 Compute Sanitizer 记录。
- **构建与回归**　全模块启用 `BUILD_TESTING` 时，CTest 注册 260 项。单个 `check_*` 目标只运行对应子集。[自动 CI](.github/workflows/ci.yml) 检查共享脚本语法，[手动 CUDA Workflow](.github/workflows/cuda-correctness.yml) 在指定 GPU Runner 上执行所选版本。
- **性能**　CUDA Event 测量 Stream 时间区间。Nsight Compute 与 SASS 用于核对指令和访存，Nsight Systems 用于关联 Host 提交与 GPU 时间线。[离线回放](integrations/EXPERIMENTS.md#reproduce)使用 Python 标准库，历史原始数据需另备。

<a id="docs"></a>

## Documentation & Research

| 阅读方向 | 文档 |
|---|---|
| CUDA 基础与矩阵计算 | [Reduce](reduce/READ_REDUCE.md) · [SGEMM](sgemm/READ_SGEMM.md) · [Softmax](softmax/READ_SOFTMAX.md) |
| Attention 与硬件分析 | [Flash Attention](flash_attention/READ_FLASH_ATTENTION.md) · [Nsight Compute CLI](profiling/USAGE.md) |
| 模型、算子与请求契约 | [Integration Guide](integrations/README.md) |
| 正确性、负向实验与复现命令 | [Experimental Evidence](integrations/EXPERIMENTS.md) |
| 算子加速、关键路径与同步消融 | [Performance Research](integrations/PERFORMANCE.md) |

<a id="limits"></a>

## Limitations & Future Work

- 当前以 FP32、SM86 为主，部分基础算子使用编译期固定尺寸。性能结果受硬件、输入规模、采样与同步边界影响。
- 模型随机初始化、冻结权重，仅支持前向 MHA。推理引擎限单设备、单请求、固定容量 KV Cache 和 Greedy 生成，不评估语言生成质量。
- Token ID 检查和逐步读取 Argmax 会引入 Host 同步。逻辑 Commit 不等待 GPU 完成，Abort 不能恢复任意异步设备错误。
- PyTorch 2.6.0+cu124 下观察到 [Inductor Snapshot Aliasing](integrations/EXPERIMENTS.md#snapshot)。编译图额外返回的 Workspace 快照可能随后被覆盖，独立复现预期以非零状态退出。

后续研究方向包括 Tensor Core 编程、混合精度 GEMM、异步数据搬运、完整 Decode 步的 CUDA Graph 重放，以及硬件计数器指导的优化。
