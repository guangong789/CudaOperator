# Integration 实验记录

覆盖 M03–M07.3-C3。当前有三个测量边界，读数不能跨边界直接比较。

| 对象 | 实验回答的问题 | 执行路径 |
|---|---|---|
| Square Attention | Python 接入、编译与 SDPA 对照 | Direct Binding 和 Dispatcher 共用 ATen Adapter 与原有 Flash Attention V2 |
| Decoder Runtime | 缓存和逐步生成能否复现完整历史重算 | Full 支持 Reference、SDPA、Native，Cached 使用 PyTorch SDPA |
| Native Cached Attention | 单 Token Decode 的线程映射和 Register Tiling 有何影响 | 独立 CUDA 可执行文件，尚未接入 PyTorch Runtime |

文中的 `out/` 路径是本地证据索引，原始产物不纳入 Git。表中时间均为实测中位数，单位 μs。CUDA Event 覆盖 Stream 上的计时间隔，可能包含提交空隙和调度成本。资源上限、数学推导和性能假设单独标明。

## 1. 环境与口径

| 项目 | 历史实验条件 |
|---|---|
| 平台 | WSL2，RTX 3060 Laptop GPU，SM86，30 SM，6 GiB 显存，3 MiB L2 |
| PyTorch | Python 3.10，PyTorch 2.6.0+cu124，JIT Extension 用 Ninja、SM86、C++/CUDA `-O2` |
| Native C1–C3 | CUDA Toolkit 12.4.131，CMake Release，CUDA C++20，`-O3 -lineinfo -Xptxas=-v` |
| 数值 | FP32 forward-only，D=64，Scale=1/8。PyTorch 数值对照关闭 TF32、Autocast 和梯度 |
| 验收 | 逐元素 `abs(actual-ref) <= 1e-5 + 1e-4 * abs(ref)`，非预期 NaN/Inf 失败。FP64 比较保留参考精度 |

依据见 [Extension Loader](pytorch/load_extension.py)、`out/integrations/pytorch/correctness/` 和 `out/m073c1/{device,build,benchmark}.log`。不同阶段的编译选项、输出分配和计时方式各异。

## 2. PyTorch Operator（M03–M06）

### 2.1 正确性与 Compiler Integration

[verify.py](pytorch/verify.py) 验证两条 Python 入口、非法输入和非默认 Stream。[correctness.py](pytorch/correctness.py) 以 Dispatcher 为主，覆盖 causal 双模式、Tile 边界、非零 Storage Offset、跨 Tile 最大值变化和数学不变量。固定 seed 2026，最终 64 个用例全部通过。

| 独立参考 | 检查数 | Max Abs | Mean Abs | 超差元素 |
|---|---:|---:|---:|---:|
| CUDA FP32 | 64 | 7.63e-6 | 3.85e-8 | 0 |
| CPU FP64 子集 | 54 | 3.17e-6 | 3.01e-8 | 0 |

**参考实现也要交叉检查。** 首轮两个失败样本中，GPU FP64 Softmax 的部分行和低至约 0.65。将保存的算子输出与 CPU FP64 重算对照，最大绝对误差均小于 3.8e-7。最终采用 CPU FP64，保留原容差。该现象仅在当时的样本和环境中得到记录。

[Compiler 验证](pytorch/compiler_validation.py) 中，FakeTensor 输出与输入无 Storage Aliasing。FX 保留 `q * 2 → cudaoperator.flash_attention → + 1`。在 `fullgraph=True` 下，Eager 和 Inductor 各通过 12 组与普通 Eager 的对照，最大绝对误差均为 0。动态形状 inspection backend 在 N=16、17、33、128、257 时复用一个图，首次 N=1 时捕获第二个图，随后 33、1 均复用。此计数只描述该 inspection backend。

本节证据以 `out/integrations/pytorch/` 为根。见 `m05b_verify.log`、`correctness/20261213T130236067637Z/results.json`、`correctness/20261213T130044781436Z/reference_diagnosis.log` 和 `m06/{results.json,run.log}`。

### 2.2 提交、设备计时与 CUDA Graph

固定 B=H=1、N=16、non-causal，观察小算子的提交成本和 Graph 摊销。下表取各实验首轮，K 为每批或每图调用数，Event 结果为批均单次时间的中位数。

| 实验 | 条件 | 实测结果 |
|---|---|---|
| Host Submission | K=5，120 对交错采样 | Direct 7.42，Dispatcher 9.99，配对差中位数 +2.57，第二轮 +2.11 |
| 普通 CUDA Event | K=20，30 批 | Native 14.57，Direct 14.75，Dispatcher 14.87 |
| Dispatcher Graph | K=1，30 批 | 普通 18.22，Replay 24.53 |
| Dispatcher Graph | K=50，30 批 | 普通 12.54，Replay 8.67 |

Host 差值包含 Python 包装、调度及分配路径差异，无法单独归因于 C++ Dispatcher。Native 预分配输出，Python 每次创建输出，三者 Event 读数接近时不足以判定优势。Graph 使用静态地址，验证了更新输入和恢复原输入后的结果。表中 Replay 不含捕获、输入复制和输出 Clone，单次 Replay 未显示优势。

证据见 `benchmark/20261213T135630974429Z_summary.csv`、`m05d/summary.csv` 和 [Graph 测量实现](pytorch/graph_benchmark.py)。

### 2.3 Square Attention 与 SDPA

[SDPA 对照](pytorch/sdpa_benchmark.py) 固定 B=1、H=4、dropout=0。首轮八个 Workload 均确认 Math 和 Efficient 可用，Auto 均选择 Efficient。三条计时路径及 Auto 对 CPU FP64 均无超差元素。下表选择长序列，末列按前三列顺序列出相对基线的峰值 Allocated 增量。

| N | Causal | Square V2 | Math | Efficient | 峰值增量 MiB |
|---:|:---:|---:|---:|---:|---|
| 1024 | 否 | 1599.40 | 677.82 | 454.74 | 1 / 37.00 / 1 |
| 1024 | 是 | 911.43 | 902.63 | 290.59 | 1 / 41.00 / 1 |
| 2048 | 否 | 5863.46 | 2501.59 | 1514.73 | 2 / 146.01 / 2 |
| 2048 | 是 | 3130.70 | 3385.10 | 892.96 | 2 / 162.01 / 2 |

在这些形状下，Square V2 与 Efficient 的峰值增量接近输出大小，Efficient 的 Event 时间最低。显存数据来自 PyTorch Allocator，不能用于推算 DRAM 流量或整个 GPU Context 占用。原始汇总见 `m05e/summary.csv`，run 为 `20261214T090003899042Z`。

## 3. Transformer 与 Stateful Runtime（M07.1–M07.2）

随机初始化的四层 Decoder 使用 MHA、H=4、Hidden Size 256、最大长度 2048。测试验证计算和状态语义，未评估语言生成质量或缓存加速比。

| 验证目的 | 代表性 CUDA 结果 |
|---|---|
| 多层 Full 对独立 CPU FP64 | B=2、T=33，Reference / SDPA / Native 的 Full Logits 最大绝对误差分别为 6.66e-7 / 7.45e-7 / 8.08e-7。Last-token 模式下 LM Head 输入长度为 1 |
| Prefill 后仅计算新增 Token | Prompt 63，连续 Decode 到 66。最后一步 Q 长度 1，Logits 对完整历史重算最大绝对误差 7.75e-7，逐层 KV 对照误差 1.60e-7 |
| 失败边界 | 中间层和 LM Head 注入可恢复异常，重试后误差均为 5.59e-7。Prefill 4 个 Token 提交后再注入未知异常，请求进入 FAILED，已提交长度仍为 4 |
| Greedy 与 EOS | P=5、G=3 时输入长度为 [5,1,1]，提交长度为 [5,6,7]。受控首步 EOS 只调用一次模型，KV 长度保持 5 |
| Host 同步风险 | Full / Prefill / Decode 可见的 `aten._local_scalar_dense` 次数为 5 / 1 / 1。生成循环另有 `argmax` 后的 `.item()`，这些计数不覆盖全部同步 |

[RequestState](inference/runtime.py) 管理连续 Storage `[layers,2,1,H,capacity,D]`。每层写入旋转后的 K 和原始 V 后，本轮可读至 `target_length`，公开前缀只读至 `committed_length`。所有层、Final Norm 和 LM Head 提交成功后统一 Commit。测试覆盖历史不变、尾部隔离、固定物理 Stride、请求隔离和非默认 Stream。逻辑 Commit 不保证 GPU 已完成。

[SDPA Cached](inference/backends.py) 对完整 Prefill 使用 causal mask，已有历史的单 Token Decode 可见全部有效 KV。[Engine](inference/engine.py) 返回的生成序列包含触发停止的 EOS。G≥1 时最后生成的 Token 尚未写入 KV，因此最终长度为 P+G−1。G=0 时跳过 Prefill。

证据见 `out/integrations/inference/m072c/` 下的 `model_cuda.log`、`runtime_cuda.log`、`cached_cuda.log`、`engine_cuda.log` 和对应 CPU 日志。CPU 套件跳过的 CUDA Stream 项在 CUDA 套件中执行。

## 4. Native Cached Attention（M07.3-B/C1）

### 4.1 正确性与资源

[Cached Baseline](../flash_attention/flash_attention_cached.cu) 支持完整 causal Prefill 和单 Token Decode。[Dedicated Decode](../flash_attention/flash_attention_decode.cu) 每个 Head 分配一个 Warp，每个 Lane 负责两个维度。三者均按 Capacity 定位 Head，只消费有效 KV 前缀。

- Baseline 通过 136 次 CPU 参考检查、272 次 GPU 数值检查及 15 项参数拒绝。
- C1 覆盖 H=1、4、8，KV 长度 1–2048 的 34 个取值、四种 Tile 余数、偏移指针、尾部污染及双 Stream。三个实现各对 FP64 并做两两对照，共 6 × 664 次比较，超差、NaN、Inf 均为 0。两个新 Launcher 各拒绝 14 项非法输入。
- B 与 C1 的代表性小矩阵均通过 Compute Sanitizer Memcheck、Racecheck、Synccheck。未对全矩阵运行 Sanitizer。

| 实现 | Threads/CTA | Registers/Thread | 动态 Shared/CTA | 最大 CTA/SM | 理论 Occupancy | 对 FP64 Max Abs |
|---|---:|---:|---:|---:|---:|---:|
| B，16×32 Tile | 128 | 52 | 20 KiB | 4 | 33.3% | 7.15e-7 |
| C1-V1，Streaming | 32 | 28 | 0 | 16 | 33.3% | 2.38e-7 |
| C1-V2，Register Tile 4 | 32 | 36 | 0 | 16 | 33.3% | 2.38e-7 |

**编译输出**显示三者均无静态 Shared、Local Memory 或 Spill。最大 CTA/SM 取自 CUDA Occupancy API。**推导**为每 SM 最多驻留 16 个 Warp，除以设备上限 48 得 33.3%。单 Warp CTA 受每 SM 16 个 Block 上限约束。未测量 Achieved Occupancy。

**SM86 SASS** 中，V1 每轮 4 条标量 LDG 和一条五级 Shuffle 链。V2 在首次 QK 浮点运算（0x600）前排列了 16 条 LDG，尾部加载带谓词。0x650–0x6b0 间四条 `SHFL.BFLY` 与独立乘加交错。处理四个有效 Token 时，V1 四轮共 8 条 `MUFU.EX2`，V2 一轮 5 条，历史状态只重缩放一次。静态指令说明存在 ILP/MLP 机会，无法量化运行时的并发访存或 Stall。

证据见 `out/m073b2/gpu.log`、两阶段目录中的 `{memcheck,racecheck,synccheck}.log`，以及 `out/m073c1/` 下的 `regression.log`、`decode.log`、`summary.log`、`build.log`、`resources.log`、`sass.log` 和 `benchmark.log`。

### 4.2 KV Length 与 Head Scaling

[Native 微基准](../flash_attention/benchmark_flash_attention_decode.cu) 固定 B=1、Capacity=2048、seed=2026。相同输入和预分配输出，单 Stream，每条路径预热 33 次，六种顺序交错采样 24 批。主表为 CUDA Graph 连续 32 个 Kernel 的 Event 时间除以 32 后取中位数，减少各 Launcher 的 Host 检查差异。普通提交另行测量。

| KV Length，H=4 | Baseline | C1-V1 | C1-V2 | Baseline / C1-V2 |
|---:|---:|---:|---:|---:|
| 1 | 5.66 | 1.52 | 1.60 | 3.54× |
| 16 | 10.46 | 6.36 | 2.94 | 3.55× |
| 64 | 26.11 | 18.40 | 6.91 | 3.78× |
| 256 | 84.94 | 59.62 | 20.77 | 4.09× |
| 512 | 168.74 | 118.24 | 40.58 | 4.16× |
| 1024 | 336.45 | 235.60 | 80.22 | 4.19× |
| 2048 | 723.09 | 836.77 | 251.44 | 2.88× |

L=1 时 V1 略快于 V2，L=2048 时 V1 慢于 Baseline。后者在普通 Launcher 连续提交中也出现，三者 Event 中位数依次为 724.64、838.16、252.86 μs。

固定 L=2048 扩大 Head 数，观察 C1-V2 的 Grid 扩展性。只有 H=4 对应当前模型。

| Heads | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| Event μs | 251.44 | 253.06 | 256.43 | 261.82 | 281.84 |
| 逻辑 KV GB/s | 16.68 | 33.15 | 65.43 | 128.16 | 238.11 |

逻辑有效带宽按 `2 × H × kv_len × 64 × 4 bytes / 时间` 计算。重复读取同一工作集可能命中缓存，实际 DRAM 带宽未知。原始样本和分组统计见 `out/m073c1/{raw,summary}.csv`，按 `mode=graph` 或 `launcher` 区分。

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

| L | C1-V2 (S=1) | S=2 | S=4 | S=8 | S=16 | S=32 | 最快 S | 加速比 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.66 | 3.71 | 3.58 | 3.78 | 4.24 | 4.96 | 1 | 1.00× |
| 16 | 2.66 | 3.77 | 3.29 | 3.42 | 3.81 | 4.51 | 1 | 1.00× |
| 32 | 3.39 | 3.65 | 2.94 | 2.75 | 3.10 | 3.72 | 8 | 1.23× |
| 64 | 5.89 | 4.93 | 3.58 | 3.10 | 3.13 | 3.74 | 8 | 1.90× |
| 128 | 10.88 | 7.48 | 4.83 | 3.79 | 3.49 | 3.87 | 16 | 3.12× |
| 256 | 20.83 | 12.58 | 7.37 | 5.12 | 4.20 | 4.25 | 16 | 4.96× |
| 512 | 40.89 | 22.78 | 12.53 | 7.86 | 5.60 | 5.05 | 32 | 8.09× |
| 1024 | 81.09 | 43.30 | 22.81 | 13.41 | 8.33 | 6.80 | 32 | 11.93× |
| 2048 | 251.06 | 130.30 | 67.10 | 35.82 | 20.99 | 17.44 | 32 | 14.40× |

**组件实测**显示，L=128 时从 S=16 增至 32，Partial 从 1.92 降至 1.76，Merge 从 1.73 升至 2.27，完整耗时从 3.49 升至 3.87。L=2048、S=32 时三者分别为 15.23、2.33 和 17.44。完整路径独立计时，组件时间仅用于分析趋势。

### 5.3 Ordinary Launch 与 CUDA Graph

两种模式均使用 Event，Ordinary 每批直接调用 Launcher 32 次。选择相同 S 对照，表中箭头表示同轮 C1-V2 → 完整 Split-KV。

| L | S | Ordinary | Graph Replay |
|---:|---:|---:|---:|
| 32 | 8 | 6.60 → 12.14 | 3.39 → 2.75 |
| 128 | 16 | 13.39 → 11.33 | 10.88 → 3.49 |
| 2048 | 32 | 252.75 → 21.17（11.94×） | 251.06 → 17.44（14.40×） |

在已测长度中，Graph 从 L=32、Ordinary 从 L=128 首次观察到分区收益。短序列对额外提交和 Merge 成本更敏感。相近配置的排序可能随测量波动改变，例如 Ordinary 在 L=512 时 S=16 和 32 仅差约 0.05 μs。这些结果只覆盖独立 Native 算子，尚未测量模型端到端加速。

本节证据位于 `out/m073c23/`。正确性见 `correctness.log` 和 `{memcheck,racecheck,synccheck}.log`，计时见 `benchmark.log`、`raw.csv` 和 `summary.csv`。按 `mode` 区分 graph 与 launcher，按 `path` 区分 C1-V2、partial、merge 和 complete。

## 6. 工程发现与待验证问题

| 已有证据 | 尚待验证 |
|---|---|
| 理论 Occupancy 相同，H=4、L=2048 时 V2 比 V1 快 3.33×。V2 多用 8 个寄存器，同时改变加载、归约和状态更新顺序 | 各变化分别贡献多少？需结合指令数、Eligible Warps 和 Long Scoreboard 等计数器判断 |
| 有效 KV 在 H=4、L=1024 时为 2 MiB，长度翻倍后为 4 MiB，超过 3 MiB L2。V1 延迟增长约 3.55× | 缓存命中变化是候选解释。尚无 L2 Hit Rate、DRAM 流量及轮换工作集对照，无法确认 Cache Thrashing |
| 固定 H=4、L=2048，S=8 已提供 32 个 Partial CTA，继续增至 S=32 时 Graph 完整耗时从 35.82 降至 17.44 | 更多可调度 Warp 和更短的分区依赖链可能有帮助，尚未测量实际 TLP、MLP 或 SM 分布 |
| H=4 时有效 KV 在 L=1536 达到 3 MiB。C2/C3 同轮 C1-V2 在 L=1280、1408、1536 的 Graph 时间为 101.15、130.81、164.93 | 增长在理论容量边界前已出现。重复访问同一工作集且未测硬件计数器，无法确定缓存效应的贡献 |

## 7. 复现入口

从仓库根目录执行，使用已配置的 CUDA 与 PyTorch 环境。保留原始数据时建议在独立工作副本中运行，部分 Python 脚本使用固定输出目录。

```bash
.venv/bin/python integrations/pytorch/verify.py
.venv/bin/python integrations/pytorch/correctness.py
.venv/bin/python integrations/pytorch/compiler_validation.py
for suite in model runtime cached engine; do
  .venv/bin/python -B -m "integrations.inference.validate_${suite}" --device cuda
done

cmake -S . -B out/repro-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCUDA_OPERATOR_MODULE=flash_attention -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=ON
cmake --build out/repro-cuda --target flash_attention_cached test_flash_attention_decode benchmark_flash_attention_decode \
  test_flash_attention_splitkv benchmark_flash_attention_splitkv
ctest --test-dir out/repro-cuda -R '^flash_attention\.(cached|decode|splitkv)\.' --output-on-failure
# 可选，标准输出为原始 CSV，标准错误记录设备与 Occupancy
out/repro-cuda/benchmark_flash_attention_decode
out/repro-cuda/benchmark_flash_attention_splitkv
```
