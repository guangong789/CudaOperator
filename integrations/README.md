# PyTorch Integration 与有状态推理

[Native Flash Attention](../flash_attention/) 通过 PyTorch Dispatcher 接入四层 Decoder。可以单独调用 CUDA 算子，也可以用同一套模型权重比较全量重算、缓存推理和逐 Token 生成。

| 想做什么 | 从哪里开始 |
|---|---|
| 跑通算子或模型 | 本页的[快速开始](#快速开始)，CPU 示例不构建扩展 |
| 核对正确性、实验条件和原始数据来源 | [实验记录与复现入口](EXPERIMENTS.md) |
| 理解算子加速如何传到端到端延迟 | [从 Kernel 到完整请求的性能研究](PERFORMANCE.md) |

[架构](#架构) · [环境与构建](#环境与构建) · [快速开始](#快速开始) · [算子契约](#算子契约) · [模型](#模型) · [请求生命周期](#请求生命周期) · [验证与测量](#验证与测量) · [已知限制](#已知限制)

## 架构

```mermaid
flowchart TD
    E["Python InferenceEngine"] -->|forward_cached| M["DecoderModel"]
    E -->|正预算时创建| R["RequestState"]
    R --> K["Static KV Cache"]
    R --> W["Split-KV Workspace"]
    M -->|forward / forward_cached| A["SelfAttention"]
    A -->|仅缓存路径按层读写| R
    A --> B["Attention Backend"]
    B -->|Reference| X["显式 Attention，仅全量重算"]
    K -->|完整存储与有效长度| B
    W -->|仅 Split-KV Decode| B
    B -->|SDPA| S["PyTorch scaled_dot_product_attention"]
    B -->|Native| D["PyTorch Dispatcher"]
    D --> C["C++ ATen Tensor Adapter"]
    C --> N["Native CUDA Launcher / Kernel"]
```

| 目录 | 职责 |
|---|---|
| [inference/](inference/) | 模型持有权重，Request 持有缓存，Engine 管理生成。三者通过显式 Backend 选择计算路径。 |
| [pytorch/](pytorch/) | Python 加载扩展和注册 Fake 实现。[csrc/](pytorch/csrc/) 负责 Binding、Schema 和 Tensor 校验，CUDA 实现在仓库根目录的 `flash_attention/`。 |
| [testing/](testing/) | 独立数学参考、数值判定、Tensor 元数据和 Dispatcher 跟踪，供验证与测量共用。 |
| [tools/](tools/) | 环境记录与统计。[m074/](tools/m074/) 负责采集、离线分析和绘图，[native/](tools/m074/native/) 提供独立测量程序。 |

模型不持有请求状态。直接调用 `forward` 时绕过 Engine 和缓存。调用 `forward_cached` 时，模型负责一次追加事务，Engine 负责多步生成和终止。

两个集成模块下的 `tests/` 放常规回归，`benchmarks/` 放计时与诊断，`experiments/` 放同步消融或 Compiler、CUDA Graph 专项实验。[reproducers/](pytorch/reproducers/) 保留独立问题复现。生产路径不依赖这些研究入口。

## 环境与构建

已验证环境为 WSL2 Ubuntu 22.04、RTX 3060 Laptop GPU（SM86，6 GiB）、Python 3.10、PyTorch 2.6.0+cu124、CUDA Toolkit 12.4.131、G++ 13.4 和 Ninja 1.10。其他组合需另行核实。以下命令均从仓库根目录运行。

```bash
# 仅首次创建环境时执行这两行
python3.10 -m venv .venv
.venv/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

source .venv/bin/activate
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
nvcc --version
c++ --version
ninja --version
```

Native 路径需要可用的 NVIDIA 驱动、Python 开发头文件和本地 CUDA Toolkit。Wheel 的 `torch.version.cuda` 表示构建版本，本地编译器版本看 `nvcc`。确保工具在 PATH 中，必要时在启动 Python 前设置 `CUDA_HOME` 指向 Toolkit 根目录。

[加载器](pytorch/load_extension.py) 使用 Ninja JIT 构建 `cudaoperator_flash_attention`，无需先运行 CMake。当前固定 `TORCH_CUDA_ARCH_LIST=8.6`、`MAX_JOBS=2`，C++ 和 CUDA 均使用 `-O2`，已验证构建采用 C++17。独立测量程序另用 CUDA C++20。

默认构建目录为 `out/integrations/pytorch/`。需要隔离构建时，在导入加载器前设置 `CUDAOPERATOR_BUILD_DIR`，例如 `export CUDAOPERATOR_BUILD_DIR="$(mktemp -d)"`。首次调用编译并加载共享库，同一进程后续调用复用模块。新进程可在同一目录增量构建。修改源码后重启 Python 再加载。构建目标固定为 SM86，换卡前需核对目标架构。

仅验证 CPU 模型时，使用已有的 PyTorch 环境即可，无需导入扩展加载器。使用下方 CUDA 示例前，确认 `torch.cuda.is_available()` 为真。

## 快速开始

下面三个 Python 片段可分别在仓库根目录的 Python 会话中运行。第一个和第三个需要 CUDA，第二个在 CPU 上运行。

### 直接调用 CUDA 算子

```python
import torch
from integrations.pytorch.load_extension import load_extension

torch.manual_seed(2026)
native = load_extension()
q, k, v = torch.randn(3, 1, 4, 33, 64, device="cuda").unbind()
y = torch.ops.cudaoperator.flash_attention(q, k, v, True)
torch.testing.assert_close(y, native.flash_attention(q, k, v, True))
print(y.shape)
```

### CPU 全量重算与缓存对照

```python
import torch
from integrations.inference.backends import SDPAAttention
from integrations.inference.config import ModelConfig
from integrations.inference.model import DecoderModel
from integrations.inference.runtime import RequestState

torch.manual_seed(2026)
cfg = ModelConfig()
model = DecoderModel(cfg, SDPAAttention()).eval()
ids = torch.tensor([[7, 11, 13, 17]])
full = model(ids)
req = RequestState("demo", cfg, 8, ids.device)
prompt = model.forward_cached(ids[:, :3], req)
step = model.forward_cached(ids[:, 3:], req, last_token_only=True)
torch.testing.assert_close(prompt, full[:, :3], atol=1e-5, rtol=1e-4)
torch.testing.assert_close(step, full[:, -1:], atol=1e-5, rtol=1e-4)
print(full.shape, step.shape, req.committed_length)
req.finish()
```

### Native Cached 与 Greedy Generation

```python
import torch
from integrations.inference.backends import NativeCachedAttention
from integrations.inference.config import ModelConfig
from integrations.inference.engine import InferenceEngine
from integrations.inference.model import DecoderModel
from integrations.inference.runtime import RequestState

torch.manual_seed(2026)
torch.backends.cuda.matmul.allow_tf32 = False
cfg = ModelConfig()
backend = NativeCachedAttention(decode_algorithm="split_kv", num_splits=8)
model = DecoderModel(cfg, backend).cuda().eval()
ids = torch.tensor([[7, 11, 13, 17]], device="cuda")

# 手动管理一个请求，按模型需求分配普通 FP32 Tensor
size = model.cached_workspace_numel(ids.device, decode=True)
scratch = torch.empty(size, device=ids.device, dtype=torch.float32)
req = RequestState("manual", cfg, 8, ids.device, workspace=scratch)
model.forward_cached(ids[:, :3], req, last_token_only=True)
step = model.forward_cached(ids[:, 3:], req, last_token_only=True)
torch.testing.assert_close(step, model(ids, last_token_only=True), atol=1e-5, rtol=1e-4)
req.finish()

# Engine 自行创建新请求，并管理所需的 Cache 和 Workspace
result = InferenceEngine(model).generate(ids, max_new_tokens=3)
assert result.generated_count == 3 and result.committed_length == 6
print(size, result)
```

手动示例中的 `size` 以 FP32 元素计。默认模型即使只用 8 个分区也预留 8448 个元素。Engine 会为生成创建独立请求，不接续手动示例中的历史。若只用 Engine，可省略手动请求段。换成 `NativeCachedAttention(decode_algorithm="c1_v2")` 即可使用单 Warp Decode，此时不传 `num_splits`，手动请求也应省略 `workspace`。

## 算子契约

调用 `load_extension()` 后，通过 `torch.ops.cudaoperator` 访问以下 [Dispatcher Schema](pytorch/csrc/registration.cpp)。

```text
flash_attention(Tensor q, Tensor k, Tensor v, bool causal) -> Tensor
cached_prefill(Tensor q, Tensor k_cache, Tensor v_cache, int kv_len) -> Tensor
cached_decode(Tensor q, Tensor k_cache, Tensor v_cache, int kv_len) -> Tensor
split_kv_decode(Tensor q, Tensor k_cache, Tensor v_cache, Tensor(a!) workspace, int kv_len, int num_splits) -> Tensor
```

张量采用同卡 CUDA FP32、strided 且 contiguous、无梯度。注意力布局为 BHND，D 固定为 64，缩放因子为 1/8。允许合法非零 Storage Offset，请勿传入 lazy negative view。四个算子都新分配与 Q 同形的输出，不与输入共享存储。

| 算子 | Q | K/V 与可见范围 |
|---|---|---|
| `flash_attention` | `[B,H,N,64]` | Q/K/V 同形且非空。因果模式下第 i 行可见 0…i，非因果模式可见所有列。 |
| `cached_prefill` | `[1,H,L,64]` | 完整 K/V 均为 `[1,H,C,64]`，前 L 个位置执行方阵因果注意力。 |
| `cached_decode` | `[1,H,1,64]` | 相同的完整缓存，当前位置 L−1 可见前 L 个 Key，使用单 Warp Register-Tiled Decode。 |
| `split_kv_decode` | `[1,H,1,64]` | 可见范围相同，先分区计算局部结果，再由 Merge 合并。 |

这里 `L = kv_len`，`1 <= L <= C`。调用者先写入当前 K/V，算子只读缓存。K 和 V 可以是同一 Storage 上不重叠的视图。维度和 Launch Grid 仍受 Native 限制，例如 Cached Prefill 和 Split-KV 的 H 不超过 65535。

**Workspace** 只有 Split-KV 会写入。设 `S = num_splits`，要求 `2 <= S <= 32`。直接调用时至少提供 `H × S × 66` 个连续的一维 FP32 元素，Storage 与 Q/K/V 独立，即使是不相交的切片也不能与输入共用 Storage。`Tensor(a!)` 声明原地修改，[Cached Adapter](pytorch/csrc/cached_attention_adapter.cpp) 在 Eager 调用时显式推进普通 Workspace 的 Version Counter。不要依赖临时内容跨调用保持不变。

**调用路径** [Direct Binding](pytorch/csrc/binding.cpp) 只暴露 Square，与 Dispatcher 共用 [Square Adapter](pytorch/csrc/flash_attention_adapter.cpp)。两类 Adapter 都切换到 Q 所在设备，使用该设备的 PyTorch Current CUDA Stream。调用者负责输入就绪、跨 Stream 依赖和张量生命周期。

**抽象执行** 在需要 FakeTensor 或 `torch.compile` 时先执行 `import integrations.pytorch.fake_registration`。[注册模块](pytorch/fake_registration.py) 先加载扩展，再注册元数据检查和独立的抽象输出。FakeTensor 只检查抽象元数据，真实地址区间和 Storage 别名仍由 Eager Adapter 检查。FX 捕获保留自定义算子节点。Compiler 和固定地址 CUDA Graph 的验证范围见下文。

## 模型

[ModelConfig](inference/config.py) 的默认值如下。

| 项目 | 默认值 |
|---|---|
| 词表 / Hidden / 层数 | 4096 / 256 / 4 |
| Query Heads / KV Heads / Head Dim | 4 / 4 / 64 |
| FFN Intermediate / 最大位置数 | 768 / 2048 |
| RoPE Theta / RMSNorm Epsilon | 10000 / 1e-5 |
| 权重与精度 | Embedding 和 LM Head 共享同一个 Parameter，FP32，冻结参数，无 Linear Bias 或 Dropout |

[DecoderModel](inference/model.py) 接受同设备、非空的 int32 或 int64 Token IDs `[B,T]`，范围为 `[0, vocab_size)`。等长 Batch 中每个 ID 都是有效 Token，0 也参与计算。完整重算位置从 0 开始。

Embedding 后依次经过独立的 Pre-RMSNorm Decoder Layer：

```text
U = X + SelfAttention(RMSNorm1(X), positions, causal=True)
Y = U + SwiGLU(RMSNorm2(U))
```

[SelfAttention](inference/attention.py) 将一次 Linear 的输出按 Q、K、V 拆分，转换到 BHND，仅对 Q/K 应用 split-half RoPE。注意力结果转回 BTHD，合并各 Head 后做输出投影。[SwiGLU](inference/primitives.py) 将合并投影拆成 Gate 和 Up，计算 `SiLU(Gate) × Up` 后下投影。

最后执行 RMSNorm 和 LM Head。默认输出 `[B,T,vocab_size]`。`last_token_only=True` 在 LM Head **之前**选取最后位置，输出 `[B,1,vocab_size]`，前面的层仍处理本轮全部输入。

| [Backend](inference/backends.py) | 完整重算 | Cached Prefill / Decode |
|---|---|---|
| `ReferenceAttention` | 显式 Attention | 不支持 |
| `SDPAAttention` | PyTorch SDPA | 可见前缀 View 上的 SDPA |
| `NativeAttention` | Flash Attention V2 | 不支持 |
| `NativeCachedAttention` | Flash Attention V2 | Native Prefill 和显式选择的 Decode |

Reference 和 SDPA 支持 CPU、CUDA。Native 要求 CUDA、D=64，必要时整理新输入的布局。缓存路径要求 B=1。首次调用即使只有一个 Token 也走 Prefill。后续单 Token Decode 使用 `c1_v2` 或 `split_kv`，由调用者显式选择，Native 路径不会静默回退到 SDPA。

## 请求生命周期

### 容量与可见性

[StaticKVCache 与 RequestState](inference/runtime.py) 为每个请求预分配一块连续 FP32 存储，布局为 `[层数, 2, 1, KV Heads, Capacity, Head Dim]`，第二维区分 K/V。默认模型取满 2048 个位置时占 16 MiB。

`Capacity` 决定物理 Head Stride，`committed_length` 决定已提交历史。每个 Head 跨度为 `Capacity × Head Dim` 个元素。缩短前缀不会改变 Head Stride，所以前缀可能不连续。Native 直接接收完整存储和逻辑长度。SDPA 切出有效 View，完整 Prefill 启用因果掩码，单 Token 增量 Decode 可见整个前缀，使用 `is_causal=False`。

### 一次 Forward 对应一次 Append

`model.forward_cached(input_ids, request, *, last_token_only=False)` 管理整个事务。空请求接收完整 Prompt `[1,T]`，已有历史时只接收新 Token `[1,1]`。默认返回本轮所有位置的 Logits，不重复返回历史结果。调用前检查配置、设备和 Workspace，容量不足时不会开始写入。

```mermaid
stateDiagram-v2
    [*] --> READY
    READY --> APPENDING: begin_append
    APPENDING --> READY: commit
    APPENDING --> READY: abort
    READY --> FINISHED: finish
    APPENDING --> FAILED: fail
    READY --> FAILED: fail
```

1. 所有层共享一个 AppendContext，写入区间固定为 `[start, target_length)`，其中 `start = committed_length`，`target_length = start + T`。
2. 各层仅投影新 Token，按全局位置旋转 Q/K，原位写入旋转后的 K 和未旋转的 V。历史 K 不再旋转。
3. `request.prefix(layer_idx)` 只读已提交历史。当前层写入后，`visible_storage(ctx, layer_idx)` 才允许借用该层完整存储并读到 `target_length`。这些视图只供读取，本轮的借用不能延续到下一次追加。过期、跨请求或重复写入均被拒绝。
4. 所有层、Final Norm 和 LM Head 成功提交后统一 Commit。事务内的 `RecoverableHostError` 触发 Abort，保留原长度，重试必须覆盖未提交数据。未知异常使请求进入 FAILED，不自动重试。若异常发生在 Commit 之后，已提交的长度不回滚。

### Workspace 与执行顺序

同一请求固定在创建它的 Host Thread 和 CUDA Stream 上。外部传入的 Workspace 必须已在该 Stream 上就绪，使用普通、无梯度的独占 Tensor，不能借给其他活跃请求。直接使用 `forward_cached` 时，调用者还要保证同一请求始终使用同一模型、权重和设备。

对 Split-KV，Engine 在生成预算大于 1 时预分配一次 Workspace，即使首个生成 Token 就是 EOS。手动请求若还要 Decode，须在构造时传入 `workspace=`，可用 `model.cached_workspace_numel(device, decode=True)` 查询大小。Runtime 按最多 32 个分区预留，各层在同一 Stream 上顺序复用。默认配置只需一块 `4 × 32 × 66 = 8448` 个 FP32 元素的缓冲区，即 33 KiB。每个请求的持久历史保存在 KV Cache 中。Commit、Finish 和 Fail 都不等待 GPU 物理完成，终止后仍要遵守异步存储的生命周期约束。

### 生成预算与 Pending Token

[InferenceEngine](inference/engine.py) 的入口为 `generate(prompt_ids, *, max_new_tokens, eos_token_id=None, capacity=None)`。每次正预算调用创建独立请求，用对象身份核对请求归属，拒绝重入。Prompt 为同设备的非空单行 Token IDs。生成期间不得替换模型或修改权重、RoPE 表及设备。返回的 `GenerationResult` 包含新 Token 元组 `generated_token_ids`、`generated_count`、`prompt_length`、`committed_length` 和 `stop_reason`。

设 Prompt 长度为 P，预算为 G。G 大于 0 时提前要求 `P + G - 1 <= capacity <= max_position_embeddings`，默认取下限。即使可能提前遇到 EOS，也按完整预算校验。

每次从末位 Logits 取 Argmax。刚生成的 Token 仍然 Pending，只有下一次输入模型才会写入 KV。生成 g 个 Token 后（g ≥ 1），共执行一次 Prefill 和 g−1 次 Decode，提交长度为 `P + g - 1`。最后一个 Token 可使输出总长度比缓存长度多 1。

遇到 EOS 时返回值包含 EOS，立即以 `EOS` 停止。用完预算则返回 `MAX_NEW_TOKENS`。G 为 0 时仍校验输入，直接返回空结果和提交长度 0，不执行 Prefill。

## 验证与测量

从仓库根目录使用 `python -m`，保留 Python 断言。使用全新目录隔离本次扩展与算子验证结果。数值对照关闭 TF32、Autocast 和梯度，采用逐元素 `atol=1e-5`、`rtol=1e-4`。独立参考和误差统计见 [testing/](testing/)。

```bash
export CUDAOPERATOR_BUILD_DIR="$(mktemp -d)"

# 共享工具和模型回归。无 GPU 时只运行 cpu
python -m unittest integrations.testing.test_shared integrations.tools.m074.test_tools
for device in cpu cuda; do
    for suite in primitives attention model runtime cached engine; do
        python -m "integrations.inference.tests.validate_${suite}" --device "$device"
    done
done

# CUDA 算子、缓存集成与失败注入
python -m integrations.pytorch.tests.verify
python -m integrations.pytorch.tests.correctness
python -m integrations.pytorch.tests.validate_cached_ops
python -m integrations.inference.tests.validate_native_cached
python -m integrations.inference.tests.validate_system failures

# Square Compiler 与 Cached Eager CUDA Graph
python -m integrations.pytorch.experiments.compiler_validation
python -m integrations.pytorch.experiments.cached_graph_validation
```

[系统验证](inference/tests/validate_system.py) 另有 `fixed`、`greedy`、`memory`、`variable` 模式。两个 Native Runtime 验证入口可用 `--output` 指定结果父目录。算子测试默认在扩展构建目录下写入结果。

[测量工具](tools/m074/__main__.py) 要求每个输出目录尚不存在。Smoke 编译独立 Native 程序和扩展，检查 Dispatcher、短推理流程和同步消融变体。它不会运行完整性能矩阵。

```bash
run=$(mktemp -d)
python -m integrations.tools.m074 --stage smoke --output "$run/smoke"
python -m integrations.inference.benchmarks.benchmark --help
python -m integrations.pytorch.benchmarks.benchmark --help
```

离线分析只需 Python 3.10+ 标准库。下例假设本地已有完整的历史采集目录，原始数据不随 Git 分发。仅有 Smoke 输出时无法回放完整矩阵。

```bash
run=$(mktemp -d)
base=out/integrations/inference
python -BS -m integrations.tools.m074 --stage matrix --input "$base/m074b" --output "$run/matrix"
python -BS -m integrations.tools.m074 --stage ablation --input "$base/m074c" --output "$run/ablation"
```

完整采集、Nsight Systems 和历史输入要求见[实验复现指南](EXPERIMENTS.md#reproduce)。各层计时与端到端收益的关系见[性能研究](PERFORMANCE.md#propagation)。

## 已知限制

- 模型使用随机初始化权重，验证计算与状态语义，没有预训练权重、Tokenizer 或语言质量保证。仅支持 FP32、Forward-only、MHA。配置可表达 GQA，模型会拒绝该配置。
- Cached Runtime 限单设备、单请求、固定容量、完整 Prefill 和逐 Token Decode。没有 Chunked Prefill、分页缓存、并发调度或复杂采样。其他 GPU 架构需要单独适配并验证。
- CUDA 上的 Token 范围校验、完整重算中的位置检查及生成时逐 Token 的 `.item()` 会引入 Host Synchronization。Cached 位置使用主机端 `range`。异步执行错误可能延后暴露，Abort 不提供通用 CUDA 恢复。
- Compiler 与 CUDA Graph 的结论限于已测算子和输入。固定地址 Replay 依赖稳定的输入及 Workspace 生命周期。整个生成循环的编译、捕获和重放尚未验证。

### Inductor Snapshot Aliasing

在 PyTorch 2.6.0+cu124、SM86 上，含 Workspace 原地修改和返回快照的编译图可出现别名。即使返回时数值正确，后续覆盖 Workspace 也可能改变旧快照。将下面两个诊断分别运行，当前环境均预期非零退出。

```bash
python -m integrations.pytorch.experiments.cached_compiler_validation
python -m integrations.pytorch.reproducers.inductor_snapshot_alias
```

两条命令应分别核对失败原因。第一项在 `inductor.B` 检测到快照别名。[独立复现](pytorch/reproducers/inductor_snapshot_alias.py) 只依赖 PyTorch，覆盖 Workspace 后 Eager 快照保持 1，Inductor 快照变成 99。生产算子只返回 Attention 输出，避免将编译图内的 Workspace 快照当作可长期保留的独立副本。诊断细节见[快照别名实验](EXPERIMENTS.md#snapshot)。尚未确定其他版本的行为。
