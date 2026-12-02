# Flash Attention

## v0 基准

`flash_attention_v0` 实现 FP32 forward。Q、K、V 和输出采用连续的 `[B, H, N, D]` 布局，支持 causal 和 non-causal。每个 CUDA block 使用 128 个线程处理一个 `(batch, head)`，外层按 32 行遍历 KV，内层按 16 行遍历 Q。K 和 V 的当前块在内层循环中复用，Q 与 KV 分别处理实际存在的尾块行。

每个有效的 Q 行由一个线程计算。Causal 模式只考虑当前位置及之前的 KV 行，完全不可见的块跳过状态更新。对当前块的有效 scores 计算局部状态。

```text
m_tile = max(S_tile)
p_tile = exp(S_tile - m_tile)
l_tile = sum(p_tile)
pv_tile = p_tile @ V_tile
```

Online softmax 将局部状态与之前的行状态合并。`O_old` 和 `O_new` 都是归一化后的输出。

```text
m_new = max(m_old, m_tile)
old_mass = l_old * exp(m_old - m_new)
tile_scale = exp(m_tile - m_new)
l_new = old_mass + tile_scale * l_tile
O_new = (old_mass * O_old + tile_scale * pv_tile) / l_new
```

每行的最大值和归一化分母存放在 workspace，占用 `2 * B * H * N * sizeof(float)` 字节。Launcher 在传入的 CUDA stream 上分配 workspace、执行 kernel 并释放 workspace。Launcher 接收运行时的 `D`，每个 block 请求 `(16 + 2 * 32) * D * sizeof(float)` 字节动态 shared memory。正确性验证和 benchmark 使用 `D=64`。

## 构建、验证与 benchmark

从仓库根目录运行以下命令。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target flash_attention_v0 bm_flash_attention --parallel
./build/flash_attention_v0
./build/bm_flash_attention
```

`flash_attention_v0` 将 GPU 输出与 `flash_attention_cpu` 对拍，检查有限值，并输出 `RESULT`、`MAX_ABS`、`MAX_REL`、`BAD_COUNT` 和 `NONFINITE_COUNT`。默认 stream 覆盖 `(B,H,N)=(1,2,256)`、`(1,2,67)` 和 `(2,3,67)` 的 causal 及 non-causal。非默认 stream 另跑 `(2,3,67)` 的 causal。所有 case 通过时返回 `0`。

`bm_flash_attention` 使用 `B=4, H=8, N=1024, D=64`。两种 attention 模式各以 v0 为基准，预热 20 次后用 CUDA Event 测量 5 批，每批 20 次。输出采用与 SGEMM 共用的计时统计格式，包含中位时延、每批样本和有效 TFLOP/s。计时覆盖 launcher 中的 workspace 分配和释放。
