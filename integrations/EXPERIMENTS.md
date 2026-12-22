# Integration 实验记录

[架构与使用指南](README.md) · **实验条件与证据** · [性能建模与系统分析](PERFORMANCE.md)

从算子到生成请求，验证对象依次从单次输出扩展到多步状态、存储生命周期和请求延迟。按问题查阅各组对照。

| 问题 | 实验 |
|---|---|
| 精度、计时边界和版本如何对齐？ | [环境与口径](#method) |
| Python 入口、SDPA 和 Compiler 的行为是否一致？ | [Square Attention](#square) · [Cached Dispatcher](#dispatcher) · [快照别名](#snapshot) |
| 增量推理能否复现全量重算？ | [模型与 SDPA 缓存](#decoder) · [Native 模型与请求](#system) |
| 如何从单 Warp 扩展到多分区？ | [Cached Baseline 与单 Warp](#warp) · [Split-KV](#split) |
| 算子收益能否传到请求？ | [分层测量与同步消融](#end-to-end) · [待验证问题](#questions) |
| 如何重新验证或回放数据？ | [复现指南](#reproduce) |

<a id="method"></a>

## 1. 环境与口径

| 项目         | 历史实验条件                                                                                   |
| ------------ | ---------------------------------------------------------------------------------------------- |
| 平台         | WSL2 Ubuntu 22.04，RTX 3060 Laptop GPU，SM86，30 SM，6 GiB 显存，3 MiB L2                                   |
| PyTorch      | Python 3.10，PyTorch 2.6.0+cu124，JIT Extension 用 G++ 13.4、Ninja 1.10、SM86、C++17、C++/CUDA `-O2`                 |
| Native C1–C3 | CUDA Toolkit 12.4.131，CMake Release，CUDA C++20，`-O3 -lineinfo -Xptxas=-v`                   |
| 数值         | FP32 forward-only，D=64，Scale=1/8。PyTorch 数值对照关闭 TF32、Autocast 和梯度                 |
| 验收         | 逐元素 `abs(actual-ref) <= 1e-5 + 1e-4 * abs(ref)`，非预期 NaN/Inf 失败。FP64 比较保留参考精度 |

依据见 [Extension Loader](pytorch/load_extension.py)、`out/integrations/pytorch/correctness/` 和 `out/m073c1/{device,build,benchmark}.log`。不同阶段的编译选项、输出分配和计时方式各异。

[独立 Attention 参考](testing/attention_reference.py)从相同 FP32 输入出发，在 CPU FP64 上显式计算分数、掩码、Softmax 和加权和。记录最大与平均绝对误差、RMSE、相对误差、非有限值及逐元素超差数。[相对误差](testing/numerical.py)的分母下限为 1e-12，仅用于诊断，验收使用上表的混合容差。模型长序列另用同权重 FP32 全量重算，转成 FP64 做误差统计不会提高参考计算本身的精度。

| 读数 | 计时范围 |
|---|---|
| API Return | Host 从调用到返回，包含内部已发生的等待，可能仍有在途工作 |
| Stream Completed | 从调用开始计至当前 Stream 同步完成，包含同步成本 |
| CUDA Event | 同一 Stream 两个 Event 之间的设备时间，可能包含 Host 未及时提交造成的空隙 |
| Kernel Active / Span | Trace 内所选 Kernel 时间区间的并集长度 / 首个开始至末个结束的跨度。两者之差可能含其他工作 |

除另有说明，算子延迟为中位数（μs）。批均值的分位数描述批次，不能当作单次调用尾延迟。构建、输入准备与预热在正式计时外，按实验分别报告同步、分配和采样方式。配对差先在同轮相减，再取中位数。

`out/` 下的路径仅作本地证据索引。下文用 `R` 表示 `out/integrations/inference/`。端到端历史采集报告记录的 HEAD 为 `8e97a73`，具体脚本以各轮 argv、源码散列和配置为准。本文命令采用 `b142c38` 整理后的目录，性能研究及发布图对应 `013ba03`。历史报告中的旧路径保留原貌。

<a id="square"></a>

## 2. PyTorch Operator（M03–M06）

### 2.1 正确性与 Compiler Integration

[verify.py](pytorch/tests/verify.py) 验证两条 Python 入口、非法输入和非默认 Stream。[correctness.py](pytorch/tests/correctness.py) 以 Dispatcher 为主，覆盖 causal 双模式、Tile 边界、非零 Storage Offset、跨 Tile 最大值变化和数学不变量。固定 seed 2026，最终 64 个用例全部通过。

| 独立参考      | 检查数 | Max Abs | Mean Abs | 超差元素 |
| ------------- | -----: | ------: | -------: | -------: |
| CUDA FP32     |     64 | 7.63e-6 |  3.85e-8 |        0 |
| CPU FP64 子集 |     54 | 3.17e-6 |  3.01e-8 |        0 |

**参考实现也要交叉检查。** 首轮两个失败样本中，GPU FP64 Softmax 的部分行和低至约 0.65。将保存的算子输出与 CPU FP64 重算对照，最大绝对误差均小于 3.8e-7。最终采用 CPU FP64，保留原容差。该现象仅在当时的样本和环境中得到记录。

[Compiler 验证](pytorch/experiments/compiler_validation.py) 中，FakeTensor 输出与输入无 Storage Aliasing。FX 保留 `q * 2 → cudaoperator.flash_attention → + 1`。在 `fullgraph=True` 下，Eager 和 Inductor 各通过 12 组与普通 Eager 的对照，最大绝对误差均为 0。动态形状 inspection backend 在 N=16、17、33、128、257 时复用一个图，首次 N=1 时捕获第二个图，随后 33、1 均复用。此计数只描述该 inspection backend。

本节证据以 `out/integrations/pytorch/` 为根。见 `m05b_verify.log`、`correctness/20261213T130236067637Z/results.json`、`correctness/20261213T130044781436Z/reference_diagnosis.log` 和 `m06/{results.json,run.log}`。

### 2.2 提交、设备计时与 CUDA Graph

[Host 测量](pytorch/benchmarks/benchmark.py)对两条路径各预热 40 次，交替采用 AB、BA 顺序，计时区外同步当前 Stream。固定 B=H=1、N=16、non-causal，观察小算子的提交成本和 Graph 摊销。下表取各实验首轮，K 为每批或每图调用数，Event 结果为批均单次时间的中位数。

| 实验             | 条件                | 实测结果                                                       |
| ---------------- | ------------------- | -------------------------------------------------------------- |
| Host Submission  | K=5，120 对交错采样 | Direct 7.42，Dispatcher 9.99，配对差中位数 +2.57，第二轮 +2.11 |
| 普通 CUDA Event  | K=20，30 批         | Native 14.57，Direct 14.75，Dispatcher 14.87                   |
| Dispatcher Graph | K=1，30 批          | 普通 18.22，Replay 24.53                                       |
| Dispatcher Graph | K=50，30 批         | 普通 12.54，Replay 8.67                                        |

Host 差值包含 Python 包装、调度及分配路径差异，无法单独归因于 C++ Dispatcher。Native 预分配输出，Python 每次创建输出，三者 Event 读数接近时不足以判定优势。Graph 使用静态地址，验证了更新输入和恢复原输入后的结果。表中 Replay 不含捕获、输入复制和输出 Clone，单次 Replay 未显示优势。

证据见 `benchmark/20261213T135630974429Z_summary.csv`、`m05d/summary.csv` 和 [Graph 测量实现](pytorch/benchmarks/graph_benchmark.py)。

### 2.3 Square Attention 与 SDPA

[SDPA 对照](pytorch/benchmarks/sdpa_benchmark.py) 固定 B=1、H=4、dropout=0。首轮八个 Workload 均确认 Math 和 Efficient 可用，Auto 均选择 Efficient。三条计时路径及 Auto 对 CPU FP64 均无超差元素。下表选择长序列，末列按前三列顺序列出相对基线的峰值 Allocated 增量。

|    N | Causal | Square V2 |    Math | Efficient | 峰值增量 MiB   |
| ---: | :----: | --------: | ------: | --------: | -------------- |
| 1024 |   否   |   1599.40 |  677.82 |    454.74 | 1 / 37.00 / 1  |
| 1024 |   是   |    911.43 |  902.63 |    290.59 | 1 / 41.00 / 1  |
| 2048 |   否   |   5863.46 | 2501.59 |   1514.73 | 2 / 146.01 / 2 |
| 2048 |   是   |   3130.70 | 3385.10 |    892.96 | 2 / 162.01 / 2 |

在这些形状下，Square V2 与 Efficient 的峰值增量接近输出大小，Efficient 的 Event 时间最低。显存数据来自 PyTorch Allocator，不能用于推算 DRAM 流量或整个 GPU Context 占用。原始汇总见 `m05e/summary.csv`，run 为 `20261214T090003899042Z`。

<a id="decoder"></a>

## 3. Transformer 与 Stateful Runtime（M07.1–M07.2）

本节记录最初的 SDPA 缓存路径。[Native 缓存接入](#system)沿用同一请求契约。随机初始化的四层 Decoder 使用 MHA、H=4、Hidden Size 256、最大长度 2048。测试验证计算和状态语义，未评估语言生成质量或缓存加速比。

| 验证目的                   | 代表性 CUDA 结果                                                                                                                           |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| 独立逐对旋转与分离投影 | 形状 [2,4,17,64] 下 Split-half RoPE 的 Q/K 最大绝对误差分别为 2.78e-7、2.57e-7，融合 Gate-Up 的 SwiGLU 对分离投影为 8.88e-8 |
| 多层 Full 对独立 CPU FP64  | B=2、T=33，Reference / SDPA / Native 的 Full Logits 最大绝对误差分别为 6.66e-7 / 7.45e-7 / 8.08e-7。Last-token 模式下 LM Head 输入长度为 1 |
| Prefill 后仅计算新增 Token | Prompt 63，连续 Decode 到 66。最后一步 Q 长度 1，Logits 对完整历史重算最大绝对误差 7.75e-7，逐层 KV 对照误差 1.60e-7                       |
| 失败边界                   | 中间层和 LM Head 注入可恢复异常，重试后误差均为 5.59e-7。Prefill 4 个 Token 提交后再注入未知异常，请求进入 FAILED，已提交长度仍为 4        |
| Greedy 与 EOS              | P=5、G=3 时输入长度为 [5,1,1]，提交长度为 [5,6,7]。受控首步 EOS 只调用一次模型，KV 长度保持 5                                              |
| Host 同步风险              | Full / Prefill / Decode 可见的 `aten._local_scalar_dense` 次数为 5 / 1 / 1。生成循环另有 `argmax` 后的 `.item()`，这些计数不覆盖全部同步   |

[模型参考](inference/tests/validate_model.py) 复用权重数值，在 CPU FP64 独立执行归一化、分离 Q/K/V、逐对旋转、逐行因果 Attention、两次残差和未融合 SwiGLU。扰动未来 Token 后，三条 Full 路径的历史 Logits 最大变化为 0，未来位置均发生变化。

[RequestState](inference/runtime.py) 管理连续 Storage `[layers,2,1,H,capacity,D]`。每层写入旋转后的 K 和原始 V 后，本轮可读至 `target_length`，公开前缀只读至 `committed_length`。所有层、Final Norm 和 LM Head 提交成功后统一 Commit。测试覆盖历史不变、尾部隔离、固定物理 Stride、请求隔离和非默认 Stream。逻辑 Commit 不保证 GPU 已完成。

[SDPA Cached](inference/backends.py) 对完整 Prefill 使用 causal mask，已有历史的单 Token Decode 可见全部有效 KV。[Engine](inference/engine.py) 返回的生成序列包含触发停止的 EOS。Prompt 长度为 P，实际生成 g≥1 个 Token 时，末个 Token 尚未写入 KV，最终提交长度为 P+g−1。零预算跳过 Prefill。

证据见 `out/integrations/inference/m072c/` 下的 `primitives_cuda.log`、`model_cuda.log`、`runtime_cuda.log`、`cached_cuda.log`、`engine_cuda.log` 和对应 CPU 日志。CPU 套件跳过的 CUDA Stream 项在 CUDA 套件中执行。

<a id="warp"></a>

## 4. Native Cached Attention（M07.3-B/C1）

### 4.1 正确性与资源

[Cached Baseline](../flash_attention/flash_attention_cached.cu) 支持完整 causal Prefill 和单 Token Decode。[Dedicated Decode](../flash_attention/flash_attention_decode.cu) 每个 Head 分配一个 Warp，每个 Lane 负责两个维度。三者均按 Capacity 定位 Head，只消费有效 KV 前缀。

- Baseline 通过 136 次 CPU 参考检查、272 次 GPU 数值检查及 15 项参数拒绝。
- C1 覆盖 H=1、4、8，KV 长度 1–2048 的 34 个取值、四种 Tile 余数、偏移指针、尾部污染及双 Stream。三个实现各对 FP64 并做两两对照，共 6 × 664 次比较，超差、NaN、Inf 均为 0。两个新 Launcher 各拒绝 14 项非法输入。
- B 与 C1 的代表性小矩阵均通过 Compute Sanitizer Memcheck、Racecheck、Synccheck。未对全矩阵运行 Sanitizer。

| 实现                   | Threads/CTA | Registers/Thread | 动态 Shared/CTA | 最大 CTA/SM | 理论 Occupancy | 对 FP64 Max Abs |
| ---------------------- | ----------: | ---------------: | --------------: | ----------: | -------------: | --------------: |
| B，16×32 Tile          |         128 |               52 |          20 KiB |           4 |          33.3% |         7.15e-7 |
| C1-V1，Streaming       |          32 |               28 |               0 |          16 |          33.3% |         2.38e-7 |
| C1-V2，Register Tile 4 |          32 |               36 |               0 |          16 |          33.3% |         2.38e-7 |

**编译输出**显示三者均无静态 Shared、Local Memory 或 Spill。最大 CTA/SM 取自 CUDA Occupancy API。**推导**为每 SM 最多驻留 16 个 Warp，除以设备上限 48 得 33.3%。单 Warp CTA 受每 SM 16 个 Block 上限约束。未测量 Achieved Occupancy。

**SM86 SASS** 中，V1 每轮 4 条标量 LDG 和一条五级 Shuffle 链。V2 在首次 QK 浮点运算（0x600）前排列了 16 条 LDG，尾部加载带谓词。0x650–0x6b0 间四条 `SHFL.BFLY` 与独立乘加交错。处理四个有效 Token 时，V1 四轮共 8 条 `MUFU.EX2`，V2 一轮 5 条，历史状态只重缩放一次。静态指令说明存在 ILP/MLP 机会，无法量化运行时的并发访存或 Stall。

证据见 `out/m073b2/gpu.log`、两阶段目录中的 `{memcheck,racecheck,synccheck}.log`，以及 `out/m073c1/` 下的 `regression.log`、`decode.log`、`summary.log`、`build.log`、`resources.log`、`sass.log` 和 `benchmark.log`。

### 4.2 KV Length 与 Head Scaling

[Native 微基准](../flash_attention/benchmark_flash_attention_decode.cu) 固定 B=1、Capacity=2048、seed=2026。相同输入和预分配输出，单 Stream，每条路径预热 33 次，六种顺序交错采样 24 批。主表为 CUDA Graph 连续 32 个 Kernel 的 Event 时间除以 32 后取中位数，减少各 Launcher 的 Host 检查差异。普通提交另行测量。

| KV Length，H=4 | Baseline |  C1-V1 |  C1-V2 | Baseline / C1-V2 |
| -------------: | -------: | -----: | -----: | ---------------: |
|              1 |     5.66 |   1.52 |   1.60 |            3.54× |
|             16 |    10.46 |   6.36 |   2.94 |            3.55× |
|             64 |    26.11 |  18.40 |   6.91 |            3.78× |
|            256 |    84.94 |  59.62 |  20.77 |            4.09× |
|            512 |   168.74 | 118.24 |  40.58 |            4.16× |
|           1024 |   336.45 | 235.60 |  80.22 |            4.19× |
|           2048 |   723.09 | 836.77 | 251.44 |            2.88× |

L=1 时 V1 略快于 V2，L=2048 时 V1 慢于 Baseline。后者在普通 Launcher 连续提交中也出现，三者 Event 中位数依次为 724.64、838.16、252.86 μs。

固定 L=2048 扩大 Head 数，观察 C1-V2 的 Grid 扩展性。只有 H=4 对应当前模型。

| Heads        |      4 |      8 |     16 |     32 |     64 |
| ------------ | -----: | -----: | -----: | -----: | -----: |
| Event μs     | 251.44 | 253.06 | 256.43 | 261.82 | 281.84 |
| 逻辑 KV GB/s |  16.68 |  33.15 |  65.43 | 128.16 | 238.11 |

逻辑有效带宽按 `2 × H × kv_len × 64 × 4 bytes / 时间` 计算。重复读取同一工作集可能命中缓存，实际 DRAM 带宽未知。原始样本和分组统计见 `out/m073c1/{raw,summary}.csv`，按 `mode=graph` 或 `launcher` 区分。

<a id="split"></a>

## 5. Split-KV Decode（M07.3-C2/C3）

### 5.1 分区、归约与正确性

固定 H，沿有效 KV 长度 L 增加并行度。[Launcher](../flash_attention/flash_attention_splitkv_api.cuh) 在 S=1 时直接调用 C1-V2，无需 Workspace。S=2…32 时，[Partial 与 Merge](../flash_attention/flash_attention_splitkv.cu) 在同一 Stream 顺序提交。

- **Partial** 每个 Warp 处理一个 Head 的一个分区。分区边界为 `floor(i × L / S)`，Capacity 仅决定 Head 的物理跨度。沿用四 Token Register Tile，尾部加载限制到当前分区末尾。
- **Workspace** 由调用者提供，连续存放未归一化的 `acc[H,S,64]` 和 `stats[H,S,2]`（局部最大值 m、指数和 l）。按 FP32 推得大小为 `H × S × 66 × 4` 字节，H=4、S=32 时为 33 KiB。空分区写入全零 acc 和 `(-∞, 0)`。
- **Merge** 每个 Head 一个 Warp。先求全局最大值 M，再按 `exp(m−M)` 同比例重缩放各分区的 acc 和 l，空分区权重为零。累加后统一归一化，避免对长度不同的分区均值等权平均。

[分层验证](../flash_attention/test_flash_attention_splitkv.cu) 覆盖 65,536 组 CPU 分区边界、22,930 个非空和 6,236 个空的 GPU 分区状态。8 组人工状态单测 Merge，最大绝对误差 7.08e-8。578 次完整调用均通过 CPU FP64、Cached Baseline、C1-V1 和 C1-V2 对照，对 FP64 最大绝对误差 3.83e-7。

默认和非默认 Stream 的同流 A→B→A 复用均通过，覆盖未提交尾部污染、非零偏移和 Workspace 边界保护。Compute Sanitizer 的 Memcheck、Racecheck、Synccheck 各运行 20 次完整调用的小矩阵，均无报错。跨 Stream 复用需要调用者另行建立依赖。

### 5.2 Partition Count Sweep

[微基准](../flash_attention/benchmark_flash_attention_splitkv.cu) 固定 B=1、H=4、D=64、Capacity=2048、seed=2026。输入、输出和 Workspace 提前分配。每条路径预热 33 次，交错采样 32 批，每批 32 次逻辑调用。下表为 CUDA Graph Replay 的 Event 批均时间中位数。S>1 每图含 64 个 Kernel 节点，按 32 次完整 Decode 计时。加速比用本轮 S=1 时间除以该行最小中位数，包含不分区选项。

|    L | C1-V2 (S=1) |    S=2 |   S=4 |   S=8 |  S=16 |  S=32 | 最快 S | 加速比 |
| ---: | ----------: | -----: | ----: | ----: | ----: | ----: | -----: | -----: |
|    1 |        1.66 |   3.71 |  3.58 |  3.78 |  4.24 |  4.96 |      1 |  1.00× |
|   16 |        2.66 |   3.77 |  3.29 |  3.42 |  3.81 |  4.51 |      1 |  1.00× |
|   32 |        3.39 |   3.65 |  2.94 |  2.75 |  3.10 |  3.72 |      8 |  1.23× |
|   64 |        5.89 |   4.93 |  3.58 |  3.10 |  3.13 |  3.74 |      8 |  1.90× |
|  128 |       10.88 |   7.48 |  4.83 |  3.79 |  3.49 |  3.87 |     16 |  3.12× |
|  256 |       20.83 |  12.58 |  7.37 |  5.12 |  4.20 |  4.25 |     16 |  4.96× |
|  512 |       40.89 |  22.78 | 12.53 |  7.86 |  5.60 |  5.05 |     32 |  8.09× |
| 1024 |       81.09 |  43.30 | 22.81 | 13.41 |  8.33 |  6.80 |     32 | 11.93× |
| 2048 |      251.06 | 130.30 | 67.10 | 35.82 | 20.99 | 17.44 |     32 | 14.40× |

**组件实测**显示，L=128 时从 S=16 增至 32，Partial 从 1.92 降至 1.76，Merge 从 1.73 升至 2.27，完整耗时从 3.49 升至 3.87。L=2048、S=32 时三者分别为 15.23、2.33 和 17.44。完整路径独立计时，组件时间仅用于分析趋势。

### 5.3 Ordinary Launch 与 CUDA Graph

两种模式均使用 Event，Ordinary 每批直接调用 Launcher 32 次。选择相同 S 对照，表中箭头表示同轮 C1-V2 → 完整 Split-KV。

|    L |    S |                 Ordinary |             Graph Replay |
| ---: | ---: | -----------------------: | -----------------------: |
|   32 |    8 |             6.60 → 12.14 |              3.39 → 2.75 |
|  128 |   16 |            13.39 → 11.33 |             10.88 → 3.49 |
| 2048 |   32 | 252.75 → 21.17（11.94×） | 251.06 → 17.44（14.40×） |

在已测长度中，Graph 从 L=32、Ordinary 从 L=128 首次观察到分区收益。短序列对额外提交和 Merge 成本更敏感。相近配置的排序可能随测量波动改变，例如 Ordinary 在 L=512 时 S=16 和 32 仅差约 0.05 μs。这些结果只覆盖独立 Native 算子，请求级对照见[第 9 节](#end-to-end)。

本节证据位于 `out/m073c23/`。正确性见 `correctness.log` 和 `{memcheck,racecheck,synccheck}.log`，计时见 `benchmark.log`、`raw.csv` 和 `summary.csv`。按 `mode` 区分 graph 与 launcher，按 `path` 区分 C1-V2、partial、merge 和 complete。

<a id="dispatcher"></a>

## 6. PyTorch Cached Operators（M07.3-D1）

### 6.1 Eager Dispatcher 与完整 KV Storage（D1.1/D1.2）

[Dispatcher](pytorch/csrc/registration.cpp) 在同一扩展中注册 [四个算子](README.md#算子契约)。Square 使用 `flash_attention`。[Adapter](pytorch/csrc/cached_attention_adapter.cpp) 接收同卡、连续的 FP32 Q `[1,H,T,64]` 和完整 K/V `[1,H,Capacity,64]`。直接传 View 的 `data_ptr()`、有效长度 L 和物理 Capacity，不打包前缀。输出独立分配，Q/K/V 只读。下表为 [CPU FP64 对照](pytorch/tests/validate_cached_ops.py)，固定 seed 2026，H=1、4、8，L 覆盖 1–2048 的代表性边界。

| Operator          | Native 路径                  | 检查数 | Max Abs | Mean Abs |
| ----------------- | ---------------------------- | -----: | ------: | -------: |
| `cached_prefill`  | T=L，完整因果 Prefill        |     37 | 5.89e-7 |  2.31e-8 |
| `cached_decode`   | T=1，C1-V2，全部有效 KV 可见 |     37 | 2.11e-7 |  1.99e-8 |
| `split_kv_decode` | T=1，S=2…32，Partial + Merge |     95 | 3.97e-7 |  1.81e-8 |

169 次对照均无超差元素、NaN 或 Inf，46 项非法输入均被拒绝，随后合法调用成功。

- **布局实测**　Case 42 的 H=4、L=31、Capacity=2048。K/V 来自同一层 Storage，元素偏移 1048576 和 1572864，区间相邻且不重叠。Q 的 Shape 为 `[1,4,1,64]`，Stride 为 `[768,64,768,1]`，偏移 256。合法 Singleton Stride 得到接受，输出 Stride 为 `[256,64,64,1]`。无效尾部改填 ±10000，结果不变。
- **复用实测**　调用者提供独立的一维 Workspace，按 View 的 `numel` 校验 `H × S × 66`，不借用底层额外容量。非默认当前 Stream 上按 S=32→8→2→16→32 复用，再依次处理四层。9 次指针不变，首尾相同输入结果一致，前后各 33 个 Canary 和各次使用范围外的尾部未改写。跨 Stream 依赖由调用者负责。
- **版本修正**　仅 Workspace 标注 `Tensor(a!)`。裸指针写入已发生时，单靠 Schema 的普通 Tensor 版本仍为 0。Adapter 在检查后、Launch 前显式调用一次 `bump_version`，普通 Workspace 在 enable_grad、no_grad 和 inference_mode 下均从 0 到 1，Q/K/V 版本不变。Inference Tensor 没有可读版本，模式外写入被拒绝。

本节及第 7 节证据以 `out/integrations/pytorch/` 为根。见 `m073d1/{before,after,cached2}.log` 和 `m073d1/final/cached_ops/20261220T090448915791Z/results.json`。

### 6.2 Compiler、Workspace 复制与版本（D1.3）

[Fake 注册](pytorch/fake_registration.py) 先加载 Extension，按元数据检查尺寸并创建独立连续输出。三个算子与 Eager 输出元数据一致，拒绝 17 项非法元数据。每个算子的 opcheck 四项均返回 SUCCESS。该版本在输入均无梯度时跳过实际 Autograd Registration 检查，未验证训练能力。

[固定图验证](pytorch/experiments/cached_compiler_validation.py) 使用 H=4、L=33、Capacity=2048。Prefill、Decode 和四种 Split-KV 图分别执行首次、预热和三次稳态调用。双调用图每次比较两个输出。五条路径共 175 个 Attention 输出通过 CPU FP64 对照，最大绝对误差 4.54e-7 以内。额外返回 `w[:64].clone()` 的 Case B 在 Inductor 下丢失快照独立性，详见第 7 节。

| 路径             | Attention 数值 | Case B 快照 | 普通 Workspace 每图版本增量，单次 / 双次 |
| ---------------- | -------------- | ----------- | ---------------------------------------- |
| Dispatcher Eager | 通过           | 通过        | +1 / +2                                  |
| FX Inspection    | 通过           | 通过        | +1 / +2                                  |
| Compile Eager    | 通过           | 通过        | +1 / +2                                  |
| AOT Eager        | 通过           | 通过        | +2 / +2                                  |
| Inductor         | 通过           | **失败**    | +2 / +3                                  |

**图与运行时证据**　AOT 图出现 `auto_functionalized_v2` 和末尾的 `copy_`。独立 Profiler 调用记录了 Dispatcher 实际收到的 Storage 地址。下表按同一次调用的原始地址 → 各算子地址列出，地址仅供组内比较。

| 路径      | 单次 S=32                 | 连续两次 S=8                           |
| --------- | ------------------------- | -------------------------------------- |
| AOT Eager | 21508392960 → 21508461568 | 21508395008 → 21508431872、21508466688 |
| Inductor  | 21508392960 → 21508392960 | 21508395008 → 21508395008、21508395008 |

AOT Eager 每次算子调用都复制完整 33 KiB Workspace，即使实际 S=2 也如此。最后一次结果写回原输入。按每次复制各读写一次推算，单调用图额外逻辑读写 132 KiB，双调用图 198 KiB，实际 DRAM 流量未知。Inductor 经 Reinplacing 后，生成代码直接传原始 Workspace，未观察到对应临时分配或 Copy-back。结合 AOT Runtime Wrapper 的版本更新、临时 Tensor 写回和 Adapter 的显式递增，可解释表中的版本差异。版本增量不宜用作 Kernel 执行计数。

**形状与整数**　Inspection Backend 依次输入 `(L,S,Capacity)` 为 (33,8,2048)、(34,8,2048)、(34,2,2048)、(34,2,512)，最后回到首组。静态累计捕获 1、2、3、4、4 次，dynamic=True 为 1、2、3、3、3 次。后者复用了 Capacity 变化的图，Python 整数 L 和 S 仍触发等值 Guard 失效。

### 6.3 Raw CUDA Graph 的 Host 与 Device 状态

[独立 Graph 验证](pytorch/experiments/cached_graph_validation.py) 在 Side Stream 捕获原始 Eager 调用，每次 Replay 更新固定地址内的 Q/K/V，未重新初始化 Workspace。三个算子各 10 次 Replay 均通过 FP64 对照。

| Split-KV，S=8              | 初始 | 预热三次后 | Capture 前 | Capture 后 | Replay 1 | Replay 2 | Replay 10 |
| -------------------------- | ---: | ---------: | ---------: | ---------: | -------: | -------: | --------: |
| Workspace Version          |    0 |          3 |          3 |          4 |        4 |        4 |         4 |
| 相对上次观察改变的有效元素 |    — |          — |          — |          0 |     2112 |     2112 |      2112 |

每次 Replay 的 2112 个有效元素均与独立 Eager 结果一致，6336 个尾部元素未变。Capture 执行 Host Adapter 并推进版本，Replay 执行捕获的 GPU 工作，未重放 Host 端 `bump_version()`。依赖版本检测 Scratch 更新可能漏掉真实写入。

证据见 `m073d13/compiler2.log`、`m073d13/cached_compiler/20261220T110913768828Z/` 的结果和生成代码，以及 `m073d13/cached_graph/20261220T110830587734Z/results.json`。

<a id="snapshot"></a>

## 7. Snapshot Aliasing 最小复现（M07.3-D1.3-X）

**已知限制**　在本机 PyTorch 2.6.0+cu124、SM86 上可稳定复现潜在的 Inductor Compiler Correctness 问题。D1.3 中 Split-KV 后返回的显式快照与 Workspace 共享 Storage。为隔离项目代码，以下四组均使用普通 FP32 Tensor、8448 元素 Workspace、64 元素快照。每条路径调用五次，编译均用固定形状和 fullgraph=True。

| 快照前的操作                               | Eager | Compile Eager | AOT Eager | Inductor     |
| ------------------------------------------ | ----- | ------------- | --------- | ------------ |
| 无写入                                     | 通过  | 通过          | 通过      | 通过         |
| 内置 `w.add_(1)`                           | 通过  | 通过          | 通过      | 通过         |
| Python Mutable Custom Op，内部 `w.add_(x)` | 通过  | 通过          | 通过      | **别名失败** |
| 原始 Split-KV                              | 通过  | 通过          | 通过      | **别名失败** |

**实测**　80 次即时数值均正确。失败路径中，后续四次写入均改变旧快照。图外覆盖 Workspace 后，快照偏离独立 CPU 副本，反向修改快照也会改写 Workspace。切片改为 `w[16:80]` 时两个指针相差 64 字节，仍共享 Storage。加 `detach()` 也未恢复独立性。

[纯 PyTorch 最小程序](pytorch/reproducers/inductor_snapshot_alias.py) 只注册一个无返回值、内部执行 `w.add_(1)` 的 Mutable Custom Op，调用后直接返回 `w.clone()`。无需 Slice、项目扩展或显式版本处理。将原始 w 从 1 覆盖为 99 后，Eager 快照仍为 1，Inductor 快照变为 99。

**中间图与生成代码**　以下顺序来自本地 PyTorch 的逐 Pass 记录。

1. AOT Functionalization 产生临时 Workspace，另有用户显式要求的 Snapshot Clone。Joint Graph 的 `remove_noop_ops` 首次移除后者，此时临时 Storage 仍独立。
2. `reinplace_inplaceable_ops` 将 `only_clone_these_tensors` 设为 `[]`。随后 `decompose_auto_functionalized` 直接使用原始 Workspace，图中已出现 `return (arg0_1,)`。最终执行没有补回独立复制。
3. 原始 Split-KV 生成代码从输入 `arg0_1` 返回切片 View。成功的内置加法路径也使用 `reinterpret_tensor`，但来自新分配的 `buf0`。应检查输出 Storage 来源，单凭 Clone 节点消失无法判断正确性。

**隔离实验与解释**　两个独立进程分别保留用户 Snapshot Clone、保留 Functionalization 的内部 Base Clone。前者在原地写入后复制输出，后者写临时 Workspace 再回写，二者均恢复独立性。证据支持两阶段优化交互导致别名变化，尚未确定唯一责任 Pass、其他版本影响范围或上游修复状态。

**工程边界**　需要历史快照时，在编译函数外、下一次写入前立即 Clone 已实测有效。当前 Split-KV 接口仅返回独立 Attention Output，内部 Scratch 的已测用法未受此快照问题影响。尚未验证完整模型编译。

证据见 `m073d13x/` 下的 `matrix/results.json`、`variants.log`、`repro.log` 和 `passes/{observe,keep_snapshot,keep_base}/`。临时 Pass 干预仅用于定位，独立复现程序不修改 Compiler。

<a id="system"></a>

## 8. Native 模型与请求生命周期（M07.3-D2/D3）

### 8.1 路由与逐步数值验证

[NativeCachedAttention](inference/backends.py) 在空请求上调用 `cached_prefill`，包括单 Token Prompt。已有历史后，C1 指 `cached_decode` 的 Register-Tiled 版本，S3、S8、S32 指 `split_kv_decode` 的分区数。每层读完整容量的视图，只消费本次可见的有效前缀。

[集成验证](inference/tests/validate_native_cached.py) 对 Prompt 长度 1、17、31、63、1024 分别执行 Prefill 与三次 Decode。SDPA、C1、S3、S32 共 80 次与 SDPA 全量重算对照，最大绝对误差 1.79e-6。四层模型生成 4 个 Token 时，每条 Native 路径捕获 4 次 Prefill 和 12 次对应的 Decode，无 SDPA 回退。

[系统验证](inference/tests/validate_system.py) 固定权重和输入历史，每步只比末位 Logits，避免采样分叉。下列二元组是（Prompt 长度，实际 Decode 次数），与生成预算差一个首 Token。

`(1,32) (17,64) (31,128) (127,64) (511,64) (1024,32) (1984,64)`

| 对 SDPA 全量重算的最大绝对误差 | SDPA Cached | C1 | S3 | S8 | S32 |
|---|---:|---:|---:|---:|---:|
| Prefill，7 次/路径 | 0 | 1.58e-6 | 1.58e-6 | 1.58e-6 | 1.58e-6 |
| Decode，448 次/路径 | 1.25e-6 | 1.67e-6 | 1.49e-6 | 1.39e-6 | 1.43e-6 |

共 2275 步，无非有限值或超差元素。另取 191 个已提交位置，将同一 SDPA 历史复制给各路径再追加一个 Token，隔离历史误差。与统一历史下的 SDPA 相比最大差 7.15e-7，同一路径自身历史与统一历史相差至多 5.22e-7。未使用尾部改填 ±10000，输出逐位相同。

**Greedy 对照**　每条路径累计生成 95 个 Token，475 次 Top-1 全部相同。参考第一与第二名的 Logit 差值均大于该步最大绝对误差的两倍，最小间隔 7.66e-4。每条 Native 路径实际记录 24 次 Prefill 和 356 次 Decode，未观察到回退。这项充分条件不能保证任意近似并列输入的选词一致性。

### 8.2 失败边界与存储回收

[失败注入](inference/tests/validate_native_failures.py) 先提交 5 个 Token，再追加 1 个。除 12 项前置检查外，在首层前、第二层写入后、Attention 后、该层返回后、Final Norm 前和 LM Head 前分别注入可恢复 Host 异常。

| 注入点或操作 | 实际观测 |
|---|---|
| 六处可恢复异常 | Abort 后 READY，长度保持 5。Workspace 版本增量依次为 0、1、2、2、4、4。重试提交至 6，指针稳定且历史不变 |
| 中间层、Final Norm 或 LM Head 未知异常 | FAILED，长度 5。拒绝继续追加 |
| Forward 已 Commit 后抛出未知异常 | FAILED，长度 6。后续独立请求仍能执行 |

逻辑回滚只收缩可见范围，已写的临时结果无需恢复。这里注入的是 Host 异常，未模拟破坏 CUDA Context 的设备错误。

[请求显存验证](inference/tests/validate_request_memory.py) 使用 S32，两组各预热 5 次、测 100 次。固定组 P=31、G=4、Capacity=2048，KV 为 16 MiB，跨层复用一块 33 KiB Workspace。交替组轮换容量 8、64、1024、1536、2048。

- 200 次请求结束检查中，Request、Cache、Storage 和 Workspace 弱引用均已失效，Allocated 相对请求前增量为 0。
- 固定组 Reserved 为 46 MiB，交替组前五次依次为 30、32、54、78、98 MiB，此后保持 98 MiB。分配器保留量不能直接用作活跃请求占用，也无法由有限轮次排除所有泄漏。

证据见 `R/m073d3/` 下 `d2/results.json`、`analysis-final.txt`、`fixed-*.json`、`greedy-*.json`、`failures-final.log`、`memory-*.json` 和 `variable-*.json`。


<a id="end-to-end"></a>

## 9. 从算子到请求的分层测量（M07.4）

固定 B=1、四层、H=4、D=64、FP32，比较 SDPA、C1 和 S32。后两者共用 Native Prefill。P 为 Prompt 长度，G 为固定生成预算，L 为本步含新 Token 的有效 KV 长度。无提前停止时，生成 G≥1 个 Token 只需 G−1 次增量 Decode。

### 9.1 计时边界与受控重叠（A / A.1）

[Pilot](inference/benchmarks/benchmark.py) 分开采集 Host、Event 和逐 Token 时间。以第一轮 SDPA、P=31 的 Prefill 为例，12 个样本中位数分别为 API 返回 4.716 ms、同步完成 4.729 ms，另测 Event 4.886 ms。跨轮读数不能相减来求 Kernel 时间。

[提交间隔对照](inference/benchmarks/benchmark_timing.py) 用两次预分配的 2048 阶 FP32 GEMM，预热 3 轮、轮换采样 10 轮。两次提交间插入指定 Host 延迟，比较中间是否同步。

| 目标延迟（ms） | 0 | 1 | 5 | 10 |
|---|---:|---:|---:|---:|
| 直接延迟，Event（ms） | 4.46 | 4.48 | 7.89 | 13.00 |
| 先等待第一个 GEMM 完成，Event（ms） | 4.75 | 5.82 | 10.55 | 15.40 |

[受控重叠](inference/benchmarks/diagnose_inference.py) 再固定第二次 GEMM 为 1024 阶，六种条件换序，预热 6 轮、测 24 轮。第一次从 512 增至 1536 阶，单独耗时从约 74 增至 1065 μs，异步组合仍在 2.95–2.98 ms。取 2048 阶时，异步和中间同步组合分别为 3363、6030 μs，同轮差中位数 2661 μs。Host 延迟与已有设备工作可以重叠，实际 Decode 的重叠量需独立观测。

证据见 `R/m074a/{gap-*,pilot-*}/results.json`、`R/m074a1/{overlap,plateau}/results.json`。

### 9.2 Native、Dispatcher 与模型 Trace

| 对照 | 条件 | 读数 |
|---|---|---|
| 独立 Native | L=2048，矩阵前、后各测一次，32 次调用批均 Event | C1 / S32 中位数之比 12.07×、11.14× |
| Dispatcher | 同轮使用相同输入文件，另进程测量 | 11.08×、11.59× |
| 四层单步 Decode | 独立 Nsight Systems 采集，L=2048，每路径 4 个窗口 | Attention 992.23 → 70.17 μs，Kernel Active 1247.39 → 324.93 μs，Span 4850.16 → 5737.26 μs |

前两行来自 `R/m074b/{before,after}/` 的 `raw.csv` 和 `dispatcher/report.json`，不能精确扣出框架开销。第三行由 [Trace 解析](tools/m074/trace.py) 按 NVTX 窗口与 CUDA correlation ID 关联。另采的 Kineto 序列用于核对算子顺序，不拼接时间戳。

在 `R/m074a1/newtarget.sqlite` 的每条路径 16 个层事件里，C1 后的投影 Launch 全部在前序 Kernel 结束前返回，S32 有 15 次到前序结束后才开始提交。投影间隙中位数从 1.45 增至 41.63 μs。这支持提交时机变化的解释，不能认定 GPU 整体空闲或 CPU 是唯一瓶颈。详见[局部收益的传递](PERFORMANCE.md#propagation)。

### 9.3 Prefill、Decode 和 Generation 矩阵（B）

[矩阵采集](inference/benchmarks/benchmark_matrix.py) 固定容量 2048。Full 覆盖 9 个 Prefill 长度、10 个 Decode 长度和 21 组请求，Repeat 独立复测其中 2、3、3 组。预热 10 轮后分 5 块，每块覆盖三条路径的全部 6 种顺序。两次均测 Wall，只有 Full 另测 Event。单步准备历史的时间排除在外，Engine 计入请求创建和终止。

| 测量对象（ms，中位数） | SDPA | C1 | S32 |
|---|---:|---:|---:|
| Full Prefill P=2048，API 返回 | 4.057 | 4.040 | 4.230 |
| 同组 Stream 完成 | 8.122 | 17.184 | 17.117 |
| Full Decode L=2048，Stream 完成 | 4.011 | 4.082 | 4.142 |
| Full 请求 P=1792、G=256，Stream 完成 | 951.597 | 936.505 | 980.718 |
| Repeat 同请求，Stream 完成 | 924.414 | 895.201 | 951.103 |
| Full 同请求，TTFT | 7.422 | 13.285 | 13.310 |
| Full 同请求，TPOT | 3.698 | 3.760 | 3.746 |
| Full 同请求，每请求 ITL P95 的中位数 | 5.201 | 5.640 | 5.289 |

**逐 Token 观测**　单独记录 `.item()` 返回时刻。TTFT 从调用开始至首个结果可读，ITL 是相邻结果的间隔，TPOT 是首个结果后各间隔的均值。G=1 没有间隔。G < 64 采 30 轮，长请求只取首尾块共 12 轮。这些是内部时间戳，不代表对外流式返回。

**配对与选表**　`R/m074b/{full,repeat}/samples.jsonl` 排除预热后，按 [overview](tools/m074/overview.py) 的 `wall/completed_ms` 对齐。上表长请求 C1−S32 同轮差中位数为 −38.41、−44.07 ms。Full 两个中位数之差为 −44.21 ms。`primary.csv` 的 Engine 行选用 API 时间，不能代替上述完成时间。

**交点敏感性**　按长度分别取 Decode 完成时间中位数，再拟合路径差。Full 总交点约 1932，逐块为 2015、−512、601、746、808。Repeat 只取 32、512、2048 三个长度，总交点约 2022。L=2048 两轮配对差区间均含零。区间外的拟合根没有对应的实测切换点，不能据此制定路由。参见[请求建模与交点](PERFORMANCE.md#request)。

### 9.4 同步消融与积压（C）

[消融变体](inference/experiments/ablation.py) 比较 A（生产路径）、B（信任内部 Argmax Token）、C（延至末尾批量回传）和 D（两项同时启用）。A-control 在实验包装内关闭两项干预，仅主测包含。各路径保留外部输入检查。固定预算、无 EOS。120 组共 9165 步同后端 Logits 对照，最大差为零。

主测的 (P,G) 覆盖 (31,1)、(31,16)、(512,64)、(31,256)、(1792,256)，复测只跑最后两组的 C1 与 S32。每组预热 10 轮，再覆盖 ABCD 的 24 种顺序。下表为最后一组的完成时间，单位 ms。交互量取联合节约减去两项单独节约之和。Recovery 取 S32 相对 C1 多节约的时间。两者均[先逐轮计算](tools/m074/factorial.py)，再汇总中位数。

| 对照 | C1 联合节约 | S32 联合节约 | C1 / S32 交互量 | Recovery 与普通 95% Bootstrap 区间 |
|---|---:|---:|---|---|
| 主测 A → D | 41.32 | 57.16 | 22.33 / 30.97 | +11.05 [−37.07, 45.79] |
| 主测 A-control → D | 43.32 | 61.26 | 12.11 / 19.34 | −6.57 [−42.01, 34.86] |
| 复测 A → D | 49.46 | 44.81 | 21.75 / 49.92 | +0.72 [−41.07, 16.11] |

S32 交互量区间从 [6.61, 59.24] 变为 [−10.83, 48.12]，对基线敏感。上表三组都未显示稳定的相对恢复。短 Prompt (31,256) 复测则为 −11.81 [−25.10, −0.09] ms。普通区间用 5000 次重采样，另以块长 4、6 检查轮间相关性。

**独立 Trace**　G=256 时 A/B/C/D 标量读取分别为 513/258/257/2 次，C/D 另有一次批量回传。另取 P=1792、G=16，A → D 同步调用从 33 减到 3。按 [Timeline](tools/m074/timeline.py) 在合格 Launch API 返回时统计已提交但尚未结束的 Kernel，计入 Prefill 尾部。C1 峰值 11 → 276，S32 为 7 → 249，四组中位数均为 2。每种条件仅一条跟踪请求，峰值无法代表稳态或硬件队列深度。

证据见 `R/m074c/{main,repeat}/samples.jsonl`、`validate.jsonl`、`prof.jsonl` 和 `trace.sqlite`。A-control 的 Recovery 另由 `R/m074d33/control-recovery.csv` 核对。研究边界见[同步干预与相对收益](PERFORMANCE.md#intervention)。

<a id="questions"></a>

## 10. 工程发现与待验证问题

| 已有证据                                                                                                          | 尚待验证                                                                                      |
| ----------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| 理论 Occupancy 相同，H=4、L=2048 时 V2 比 V1 快 3.33×。V2 多用 8 个寄存器，同时改变加载、归约和状态更新顺序       | 各变化分别贡献多少？需结合指令数、Eligible Warps 和 Long Scoreboard 等计数器判断              |
| 有效 KV 在 H=4、L=1024 时为 2 MiB，长度翻倍后为 4 MiB，超过 3 MiB L2。V1 延迟增长约 3.55×                         | 缓存命中变化是候选解释。尚无 L2 Hit Rate、DRAM 流量及轮换工作集对照，无法确认 Cache Thrashing |
| 固定 H=4、L=2048，S=8 已提供 32 个 Partial CTA，继续增至 S=32 时 Graph 完整耗时从 35.82 降至 17.44                | 更多可调度 Warp 和更短的分区依赖链可能有帮助，尚未测量实际 TLP、MLP 或 SM 分布                |
| H=4 时有效 KV 在 L=1536 达到 3 MiB。C2/C3 同轮 C1-V2 在 L=1280、1408、1536 的 Graph 时间为 101.15、130.81、164.93 | 增长在理论容量边界前已出现。重复访问同一工作集且未测硬件计数器，无法确定缓存效应的贡献        |

<a id="reproduce"></a>

## 11. 复现指南

从仓库根目录执行，先按[环境与构建](README.md#环境与构建)激活 Python 环境。保留断言，每轮使用新的输出目录。Git 包含采集、分析、测试源码和已发布图表。历史 JSON、CSV、SQLite、工具链和原始 GPU 环境需另备。专用论文绘图源码已独立归档，仓库内的标准库图表用于检查数据，不生成相同版式的发布图。

### CPU 与共享工具

```bash
python -m unittest integrations.testing.test_shared integrations.tools.m074.test_tools
for suite in primitives attention model runtime cached engine; do
    python -m "integrations.inference.tests.validate_${suite}" --device cpu
done
```

### CUDA Extension、系统验证与快速 Smoke

使用 SM86 环境。CPU 循环改用 `--device cuda` 即可覆盖 CUDA 模型。算子回归、真实请求和编译实验各自运行，隔离进程内的注册状态。

```bash
run=$(mktemp -d)
export CUDAOPERATOR_BUILD_DIR="$run/extension"
python -c 'from integrations.pytorch.load_extension import load_extension; load_extension()'
python -m integrations.pytorch.tests.verify
python -m integrations.pytorch.tests.correctness
python -m integrations.pytorch.tests.validate_cached_ops
python -m integrations.inference.tests.validate_native_cached --output "$run/native"
python -m integrations.inference.tests.validate_system failures --output "$run/system"
python -m integrations.tools.m074 --stage smoke --output "$run/smoke"
```

长序列、选词与回收检查分别用 `fixed`、`greedy`、`memory`、`variable` 替换 `failures`。以下两条独立验证 Square Compiler 和 Cached CUDA Graph。

```bash
python -m integrations.pytorch.experiments.compiler_validation
python -m integrations.pytorch.experiments.cached_graph_validation
```

### 已知失败的独立诊断

分别运行。原环境下第一条报告 `inductor.B: snapshot alias`，第二条只需 PyTorch，检测旧快照被覆盖并触发 `AssertionError`，均退出 1。只有核对到[相同别名现象](#snapshot)才算复现，其他异常应另查。

```bash
python -m integrations.pytorch.experiments.cached_compiler_validation
python -m integrations.pytorch.reproducers.inductor_snapshot_alias
```

### 独立 Native CUDA

```bash
build=$(mktemp -d)
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCUDA_OPERATOR_MODULE=flash_attention -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=ON
cmake --build "$build" --target flash_attention_cached test_flash_attention_decode \
  benchmark_flash_attention_decode test_flash_attention_splitkv benchmark_flash_attention_splitkv
ctest --test-dir "$build" -R '^flash_attention\.(cached|decode|splitkv)\.' --output-on-failure
# 可选，标准输出为原始 CSV，标准错误记录设备与 Occupancy
"$build/benchmark_flash_attention_decode"
"$build/benchmark_flash_attention_splitkv"
```

### 完整采集与 Nsight Systems

[采集器](tools/m074/collect.py) 为各阶段创建新目录。`collect-b` 包含算子前后测和 Full / Repeat 矩阵。`collect-a1`、`collect-c` 会执行 Nsight Systems 的 CUDA / NVTX Capture 和 SQLite 导出，需可用的 `nsys` 与采集权限，可用 `NSYS` 指定可执行文件。`--full` 显式启动长实验。

```bash
run=$(mktemp -d)
python -m integrations.inference.benchmarks.benchmark_timing --output "$run/gap"
python -m integrations.tools.m074 --stage collect-b --full --output "$run/m074b"
python -m integrations.tools.m074 --stage collect-a1 --full --output "$run/m074a1"
python -m integrations.tools.m074 --stage collect-c --full --output "$run/m074c"
```

### 历史数据离线回放

仅需 Python 3.10+ 标准库。`base` 也可设为上面的 `$run`。按[输入清单](tools/m074/__main__.py)提供完整采集材料，Smoke 不能替代。若输入含历史 `prefill/`、`repeat/`，measurement 会额外读取这两组。ablation 在有 `trace.sqlite` 时一并重建时间线。

```bash
base=out/integrations/inference
dest=$(mktemp -d)
python3 -BS -m integrations.tools.m074 --stage measurement --input "$base/m074a1" --output "$dest/measurement"
python3 -BS -m integrations.tools.m074 --stage projection --input "$base/m074a1" --output "$dest/projection"
python3 -BS -m integrations.tools.m074 --stage matrix --input "$base/m074b" --output "$dest/matrix"
python3 -BS -m integrations.tools.m074 --stage ablation --input "$base/m074c" --output "$dest/ablation"
```

**复核范围**　本文数值来自历史轮次。文档定稿时重跑了共享测试、三个快速示例、干净构建、Square 和 Cached 算子回归、CPU 模型与请求套件、CUDA 模型、Native 集成、失败注入及 Smoke。离线回放核对了矩阵、消融、投影和受控重叠数据。未重新采集完整性能矩阵、长期显存序列、Sanitizer、Compiler 矩阵或 Nsight Trace。
