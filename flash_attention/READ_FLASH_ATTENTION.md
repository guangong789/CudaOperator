# Flash Attention

<p align="center">
  <img src="assets/image.png" alt="alt text">
</p>

```math
Q,K,V\in\mathbb{R}^{B\times H\times N\times D}
```

```math
\mathrm{Attention}(Q, K, V) = \mathrm{Softmax}\left(\frac{QK^\top}{\sqrt{D}}\right)V
```

其中 $B$ 表示 Batch Size，$H$ 表示 Head 数量，$N$ 表示 Sequence Length，$D$ 表示 Head Dim。

不同 Batch、Head 的 Attention 相互独立，计算时可以只考虑 $Q,K,V\in\mathbb{R}^{N\times D}$。

## 1. FAv0 — 数学基础与基线实现

### 1.1 Attention 的数学基础

#### Q、K、V 的张量表示

Query 表示当前 Token 希望寻找什么信息；Key 表示每个 Token 提供什么样的匹配特征；Value 表示每个 Token 实际能够提供什么内容。

#### QK^T

```math
{Q}\cdot{K^\top}={A}
```

```math
A_{ij}=q_i\cdot k_j=\sum_{d=0}^{D-1}Q_{i,d}K_{j,d}
```

A 矩阵中的每个元素表示第 i 个 Query 与第 j 个 Key 的点积匹配程度。

#### 缩放因子

假设 $Q, K$ 各维度独立，且均值为 $0$、方差为 $1$：

- **未缩放时**：$D$ 个独立分量相乘并累加，会使点积的方差放大为 $D$（标准差为 $\sqrt{D}$）。维度 $D$ 越大，数值波动越剧烈。
- **除以 $`\sqrt{D}`$ 后**：方差被重新拉回 $1$，从而消除维度大小对注意力分数分布的影响：

  $`\displaystyle \mathrm{Var}\left(\frac{QK^\top}{\sqrt{D}}\right) = 1`$

对每一行独立执行 Softmax，对于固定的 Query i，需要遍历所有 Key。不同 Row 之间不存在数学上的归一化依赖。

#### PV 计算

完成 Softmax 之后，得到 $P \in \mathbb{R}^{N \times N}$ ，然后 $O = PV$ ，得到一个 $N \times D$ 的矩阵，表示根据 Query 与 Key 的匹配关系，对 Value 向量进行的加权聚合。

#### 因果注意力（Causal Attention）

位置 $i$ 的 Query 只关注满足 $j\leq i$ 的 Key，也就是当前位置及之前的 Token。逐行 Softmax 只在这些可见位置上归一化，未来位置的权重为 $0$。

在 $N\times N$ 的分数矩阵中，可见位置构成包含对角线的下三角，共有 $N(N+1)/2$ 个 Query–Key 对。Non-causal Attention 则包含全部 $N^2$ 对。随着序列变长，Causal Attention 的有效 QK/PV 计算量约为 Non-causal 的一半，两者的渐近时间复杂度均为 $\Theta(N^2D)$。

### 1.2 数值稳定的 Softmax

对于包含 $N$ 个元素的 Score Vector $`\mathbf{x}=(x_0,x_1,\ldots,x_{N-1})`$，其 Softmax 定义为：

```math
p_i=\frac{e^{x_i}}{\sum_{j=0}^{N-1}e^{x_j}}
```

对于 FP32，当指数 $`x_i`$ 过大时，$`e^{x_i}`$ 会发生溢出，并且即使每一个指数结果都是有限值，它们的求和也仍然可能发生 Overflow ；而当 $`x_i`$ 为过小的负数，又有可能使结果 $`e^{x_i}`$ 小于有效表示范围。

#### 平移不变性

```math
p'_i = \frac{e^{x_i-C}}{\sum_j e^{x_j-C}} = \frac{e^{-C}e^{x_i}}{e^{-C}\sum_j e^{x_j}} = \frac{e^{x_i}}{\sum_j e^{x_j}}
```

```math
\mathrm{Softmax}(\mathbf{x}-C)=\mathrm{Softmax}(\mathbf{x})
```

对 Score Vector 减去常数 $C$ 后，结果维持不变。Softmax 的相对权重取决于 Score 之间的差值，而不是 Score 的绝对数值。

#### 数值稳定性

综合考虑上下界，选择常数 $`C = \max_{0 \leq j < N} x_j`$ 。此前 $\sqrt{D}$ 的 Scaling 主要是为了控制 Score 的波动；而这里的 Maximum Subtraction ，主要是为了改善数值稳定性，是数学上的**等价变换**。

### 1.3 在线 Softmax

#### 在线状态更新

将两个 Tile 抽象为状态 $`\mathcal{S}_A=(m_A,l_A)`$ 与 $`\mathcal{S}_B=(m_B,l_B)`$，取统一基准 $`m=\max(m_A,m_B)`$ 并通过缩放因子 $`\alpha=e^{m_A-m}`$、$`\beta=e^{m_B-m}`$ 合并（$`l=\alpha l_A+\beta l_B`$），得到 Online Softmax 的通用状态合并公式：

```math
\begin{aligned}
m &= \max(m_A, m_B) \\
l &= l_A e^{m_A - m} + l_B e^{m_B - m}
\end{aligned}
```

**Online Softmax 递推推导**（序列 $`x_0, x_1, x_2`$ 为例）：

- **$`n=0`$**：$`m_0 = x_0`$，$`l_0 = e^{x_0 - m_0}`$
- **$`n=1`$**：$`m_1 = \max(m_0, x_1)`$

  $`\displaystyle l_1 = e^{x_0 - m_0 + m_0 - m_1} + e^{x_1 - m_1} = l_0 e^{m_0 - m_1} + e^{x_1 - m_1}`$

- **$`n=2`$**：$`m_2 = \max(m_1, x_2)`$

  $`\displaystyle l_2 = \left(e^{x_0 - m_1} + e^{x_1 - m_1}\right)e^{m_1 - m_2} + e^{x_2 - m_2} = l_1 e^{m_1 - m_2} + e^{x_2 - m_2}`$

推广到第 $n$ 步的通用递推公式（其中 $`m_n = \max(m_{n-1}, x_n)`$）：

```math
l_n = l_{n-1} e^{m_{n-1} - m_n} + e^{x_n - m_n}
```

局部正确的状态不一定能够直接组合成全局正确的状态，局部状态的合并需要在**相同的基准**下进行。

#### 数值正确性

Online Softmax 用 $(m,l)=(-\infty,0)$ 表示还未看到任何有效 Score 的空状态。$-\infty$ 和 $0$ 分别是 Maximum Reduction 和 Sum Reduction 的单位元，即 $\max(-\infty,x)=x$、$0+x=x$。第一个含有可见 Score 的 Tile 给出初始最大值和指数和，完全不可见的 Tile 对已有状态没有贡献。

在实数运算中，各 Tile 的状态换算到同一基准后，改变分块或合并顺序仍会得到数学上等价的 Softmax。浮点加法每一步都可能发生舍入，合并顺序的变化可能产生数值差异，因此 Bitwise Equality 是更严格的要求。

### 1.4 分块 Attention

#### Q Tile 与 K/V Tile

对单个 Head，$Q,K,V\in\mathbb{R}^{N\times D}$，沿 Sequence Dimension 进行分块，定义 $`B_Q`$ 为 Query Tile Size，$`B_K`$ 为 Key/Value Tile Size：

```math
Q_i \in \mathbb{R}^{B_Q\times D}, \quad K_j,V_j \in \mathbb{R}^{B_K\times D}
```

对应的 Tile 数量为：

```math
T_Q = \left\lceil\frac{N}{B_Q}\right\rceil, \quad T_K = \left\lceil\frac{N}{B_K}\right\rceil
```

#### Tile Pair 计算

对于任意一对 $Q$ Tile 与 $K/V$ Tile，按以下三步完成局部计算：

1. 局部 Score Matrix：计算 $`S_{ij} = Q_i K_j^\top / \sqrt{D} \in \mathbb{R}^{B_Q \times B_K}`$。
2. 逐行统计量：依次求取 Tile-local Maximum $`m_{t,r} = \max_c S_{r,c}`$、未归一化指数权重 $`W_{r,c} = e^{S_{r,c} - m_{t,r}}`$，以及局部 Normalizer $`l_{t,r} = \sum_c W_{r,c}`$。
3. 未归一化 Value Contribution：累加得到当前 Tile 的输出贡献 $`U_t = W V_j \in \mathbb{R}^{B_Q \times D}`$。

此时的 $W$ 还不是最终的 Attention Probability Matrix。与 Tiled GEMM 不同，Attention 无法直接将各个 Tile 的独立计算结果相加，GEMM 只需要维护普通的累加状态，而 Attention 需要维护包含 Maximum、Normalizer 和 Output 的在线状态。

#### Shared Memory 容量限制

1. 容量公式：在 FP32 与紧凑 Single-buffer Layout 下，各 Tile 占用为 $`S_Q = 4B_QD`$、$`S_K = S_V = 4B_KD`$，单个 CTA 所需的总 Dynamic Shared Memory 为 $`S_{\mathrm{CTA}} = 4D(B_Q + 2B_K)`$。
2. 资源不对称性：由于 $`B_K`$ 需要同时驻留 $K$ 和 $V$ 两个矩阵，其敏感度为 $`\partial S_{\mathrm{CTA}} / \partial B_Q = 4D`$ 与 $`\partial S_{\mathrm{CTA}} / \partial B_K = 8D`$——同等 Tile Size 增量下，$K/V$ 方向的 Shared Memory 消耗是 $Q$ 方向的**两倍**。
3. 核心权衡：增大 Tile Size 虽能提升 Data Reuse 并减少循环次数，但会推高 Shared Memory 与 Register Pressure，进而降低 CTA Residency。因此，Tile Size 的选择本质上是 Data Reuse、Resource Consumption 与 Parallelism 三者之间的权衡。

### 1.5 Kernel 执行模型

#### KV 外层循环（KV-Outer）

FAv0 采用 KV-Outer Execution Model，每个 CTA 负责一个完整的 Head。每轮先把一个 K/V Tile 加载到 Shared Memory，再依次遍历所有 Q Tile。各 Q Tile 复用同一份 K/V，完成局部 QK、Softmax 和 PV，并通过 Online Softmax 将当前贡献合并到对应 Query Row 的状态中。

从单个 Query Row 看，每轮只合并一个 K/V Tile 的贡献，下一轮遍历到这一行时还要接着算。因此，FAv0 在 Global Memory 中按行保存最大分数 $m$、指数和 $l$ 和部分输出 $O$，供后续 K/V Tile 继续更新。

#### CTA 与线程映射

| Execution Level  | Ownership                                        |
| ---------------- | ------------------------------------------------ |
| Grid             | 所有 Batch 和 Head（展平为 $B \times H$ 个 CTA） |
| CTA              | 单个完整的 Head                                  |
| Computing Thread | 当前 $Q$ Tile 中的单个 Query Row                 |

负载分工：每个 CTA 包含 128 个线程，全体线程共同参与 $Q/K/V$ 的数据加载；由于 $`B_Q = 16`$，每次 Tile Pair 仅由满足 `tid < q_rows`（前 16 个）的线程负责实际计算，各自独立处理一行 Query。

单线程计算流：计算线程串行完成四步操作——沿 Head Dimension 累加点积（QK）$\rightarrow$ 求行内局部最大值与归一化因子（Softmax）$\rightarrow$ 沿 KV 序列维度累加输出贡献（PV）$\rightarrow$ 更新该行对应的 $m/l/O$ 状态（State Merge）。

### 1.6 正确性验证

#### 边界条件与测试覆盖

测试使用 CPU reference 和误差容限核对同一输入，并检查 causal、尾块等边界用例。用例清单见[附录 B](#b-正确性测试覆盖)。

对于 Sequence Length 不整除 Tile Size 的情况，最后一个 Tile 的实际有效行数为：

```math
\begin{aligned}
q_{\mathrm{rows}}&=\min(B_Q,N-q_{\mathrm{start}})\\
kv_{\mathrm{rows}}&=\min(B_K,N-kv_{\mathrm{start}})
\end{aligned}
```

**Tile Capacity 与 Runtime Validity 相互分离**：Shared Memory 按固定 Tile Size 分配，而数据加载、计算及结果写入均受到实际有效元素数量的约束。

### 1.7 性能基线与瓶颈分析

#### 性能基线

| Metric                   | Causal  | Non-causal |
| ------------------------ | ------- | ---------- |
| NCU Kernel Duration (ms) | 90.096  | 172.937    |
| Effective GFLOPs         | 4.299   | 8.590      |
| Effective TFLOP/s        | 0.04805 | 0.04934    |
| SM Throughput            | 8.08%   | 8.13%      |
| DRAM Throughput          | 1.84%   | 1.43%      |

总体性能来看，FAv0 的 Causal 与 Non-causal 的有效计算吞吐率接近，执行时间基本随有效计算量变化；SM Throughput 仅为 8% 左右，计算资源未得到充分利用；DRAM Throughput 不到 2%，也没有表现出 memory bound 的特征。

#### Grid 级并行度不足

| Hardware Resource  | Value   |     | Launch Metric         | FAv0   |
| ------------------ | ------- | --- | --------------------- | ------ |
| SM Count           | 30      |     | Grid Size             | 32     |
| Max Warps / SM     | 48      |     | Threads / CTA         | 128    |
| Max Threads / SM   | 1536    |     | Warps / CTA           | 4      |
| Max CTAs / SM      | 16      |     | Registers / Thread    | 70     |
| Registers / SM     | 65536   |     | Dynamic Shared Memory | 20 KiB |
| Shared Memory / SM | 100 KiB |     | Waves per SM          | 0.27   |

对于 FAv0，按照寄存器数量来计算每个 SM 的 CTA 最大驻留数量，是 $65536 / 70 = 936$ 个线程，$936 / 128 = 7$ 个 CTA，即为 $4 \times 7 = 28$ 个 warp，理论 Occupancy 为 $`28 / 48 = 58.33\%`$；按照 shared memory 计算，最多驻留 $100 / 20 = 5$ 个 CTA，但是 CUDA 在启动线程的时候还会自动为每个 CTA 分配 1 KiB 共享内存，所以理论 Occupancy 为 $`4 \times 4 / 48 = 33.33\%`$，此时整个设备的理论最大 CTA 数量为 $4 \times 30 = 120$，而按照实际测试的 $B \times H = 32$，一共启动了 32 个 CTA，符合 NCU 测到的 $\text{Waves per SM} = 0.27 = 32 / 120$，FAv0 的理论驻留容量受 Shared Memory 限制，但实际 Occupancy 主要受 Grid 限制。

#### 线程负载不均

causal 与 non-causal 版本的 warp scheduler statistics基本一致，都很低，每时钟周期每调度器的 active warps 只有 1.07，并且 eligible 和 issued 相等，均为 0.08，完全没有延迟隐藏，scheduler 在 92% 的时间内都空转，缺少合法能发射的 warp。

由于 FAv0 设置的 BLOCK_Q = 16，采用 one thread per row 的计算，导致一个 CTA 的四个 warp 中，只有第一个 warp 的前 16 个lane实际参与计算，这样不仅造成了严重的 barrier stall，也在线程内部产生了单 accumulator 串行计算链依赖，进一步加重了等待延迟。

#### 共享内存 Bank 冲突

在共享内存采用行主序，D = 64 的情况下，$\mathrm{bank}(r,d) = (rD + d) \bmod 32 = (64r + d) \bmod 32 = d \bmod 32$，此时不同的线程即不同的 row index 完全不影响 bank 映射，导致 16 个 lane 的相同 dim 都会映射到相同 bank，造成 16-way Bank Conflict。

K/V Tile 虽然也是采用的同样布局，但是 K/V 对 shared 的访问不是线程索引相关的，每个线程到循环中的同一个节点都是访问同一个索引地址，能够触发 Broadcast。

### 1.8 小结与 FAv1 的优化动机

FAv0 通过 Tiling 与 Online Softmax 避免了完整 Attention Matrix 物化，建立了具有数值正确性的 Flash Attention 基线实现。

从 NCU 的性能分析结果来看，当前 Kernel 存在上面三个主要问题：

- **Grid-Level Parallelism 不足**：One CTA per Head 的任务划分方式限制了独立 CTA 的数量，无法充分利用 SM 的理论驻留容量。
- **CTA 内部计算资源利用不足**：One Thread per Row 的计算方式导致 Warp 间负载不均、Lane 参与率偏低以及严重的 Barrier Stall，同时 QK 和 PV 中的单 Accumulator 结构限制了指令级并行度。
- **Shared Memory 访问效率低**：Q 的 Row-major Layout 与当前Thread Mapping 不匹配，导致计算 Warp 产生严重的 Bank Conflict。

FAv1 的核心目标是在保持整体执行模型与数学语义不变的前提下，提高 CTA 内部的计算效率与片上存储访问效率。

## 2. FAv1 — 实现层优化

### 2.1 分层并行模型

从 GPU 的整体任务划分到单线程内部的指令执行，可以将 Kernel 的并行效率划分为四个分析层次：

| Parallelism Level     | Optimization Objective                   |
| --------------------- | ---------------------------------------- |
| **Grid-Level**        | 提供独立 CTA，充分利用 SM 资源           |
| **Warp-Level**        | 提供 Eligible Warps，提高指令发射效率    |
| **Lane-Level**        | 提高 Warp Instruction 中的有效线程参与率 |
| **Instruction-Level** | 增加独立指令链，隐藏指令执行延迟         |

这四个层次不是相互独立，而是共同决定 GPU 的有效计算吞吐率。

#### Grid 级并行（Grid-Level Parallelism）

Grid-Level Parallelism 主要关注独立 CTA 的数量以及任务在不同 SM 之间的分配情况。设 Grid Size 为 $G$，SM 数量为 $S$，每个 SM 在当前资源约束下最多能够驻留 $C$ 个 CTA，则整个 GPU 的理论 CTA 驻留容量为 $`C_{\mathrm{total}} = S \times C`$，执行 Waves 定义为：

```math
\mathrm{Waves} = \frac{G}{S \times C}
```

当 $`G < C_{\mathrm{total}}`$ 时，即使单个 CTA 的资源配置允许更高的 Occupancy，也无法充分利用硬件的驻留资源。Grid 级并行还取决于不同 CTA 之间的负载均衡程度，如果部分 CTA 提前结束，而剩余 CTA 不足以填满 GPU 的驻留容量，就会产生 **Tail Effect**，降低 Kernel 后期的资源利用率。

#### Warp 级并行（Warp-Level Parallelism）

Warp-Level Parallelism 主要关注 SM 内部 Warp Scheduler 的指令供给情况。Warp 调度过程中存在三个核心状态（$\mathrm{Issued} \subseteq \mathrm{Eligible} \subseteq \mathrm{Active}$）。

Active Warp 可能由于数据依赖、访存延迟或 Barrier 同步等原因而无法进入 Eligible 状态。GPU 通过在多个独立 Warp 之间交错发射指令来实现 **Latency Hiding**。

在 FAv0 中，一个 CTA 的计算集中在单个 Warp，其余三个 Warp 在完成数据加载后必须等待计算 Warp 到达 Barrier，导致大量 Active Warps 无法转化为 Eligible Warps。

FAv1 重新组织 CTA 内部的计算任务，使四个 Warp 共同承担 Attention 计算，减少 Barrier Waiting，在不改变 Resident Warps 数量的情况下提升了 Warp 的就绪。

#### Lane 级并行（Lane-Level Parallelism）

Lane-Level Parallelism 主要关注 SIMT 执行过程中每条 Warp Instruction 的有效线程参与程度。对于一条 Warp Instruction，其有效执行线程集合为 Active Mask 与 Predicate Mask 的交集，即 $`M_{\mathrm{effective}} = M_{\mathrm{active}} \cap M_{\mathrm{predicate}}`$。

降低 Lane Participation 的常见因素有两种：

- **Warp Divergence**：同一 Warp 内的线程进入不同控制流路径，导致各分支上的指令只能由部分 Lane 参与执行。
- **Predication**：通过指令谓词控制各 Lane 是否实际提交结果，虽然能避免部分显式分支，但谓词为假的 Lane 不产生有效计算。

FAv1 使用 One Subwarp per Row 的方式，使参与核心计算的线程数扩大至 $16 \times 8 = 128$，即整个 CTA 的全部线程。这让原本仅负责数据加载和同步的线程也参与到核心计算中，改善了 Warp 级负载均衡与 Lane 级参与率。

#### 指令级并行（Instruction-Level Parallelism）

Instruction-Level Parallelism（ILP）主要关注同一线程的指令流中是否存在可独立执行的指令。对于单 Accumulator 的累加结构 $`a_{i+1} = a_i + x_i y_i`$，每次累加都依赖前一次的结果，形成 **Loop-carried Dependency** 计算依赖链。即使编译器对循环进行展开，也无法消除这条串行数据依赖链。

提高 ILP 的一种方式是引入 $I$ 个独立的 Accumulator，将单一串行累加链拆分为多条互不依赖的累加链。使不同 Accumulator 对应的乘加指令可以交错发射，为指令调度和延迟隐藏提供更多空间。

##### TLP 与 ILP 的权衡

TLP 通过不同 Warp 或线程之间的独立任务提供并行性，而 ILP 通过单线程内部的独立指令提供并行性。

提高 ILP 需要维护更多独立的计算状态，这会增加 Register Pressure 并可能降低 CTA Residency，压缩可用于延迟隐藏的 TLP，形成 $\text{TLP} \longleftrightarrow \text{Register Pressure} \longleftrightarrow \text{ILP}$ 的资源权衡。

### 2.2 Subwarp 线程映射

#### 从 Thread per Row 到 Subwarp per Row

FAv1 将每个 Query Row 的计算所有权从单个线程扩大到一个包含 $G=8$ 个线程的 Subwarp，保持 $`B_Q=16`$ 与 128 Threads/CTA 不变。

每个 CTA 包含 16 个 Subwarp，每个 Warp 包含 4 个 Subwarp，使全部 128 个线程均能够参与完整 Q Tile 的主要 Attention 计算。

线程索引的计算与 Shuffle Mask 的构造见[附录 D](#d-subwarp-线程索引与-shuffle-mask)。

#### Shuffle Mask 与 Width

Shuffle Mask 与 Shuffle Width 分别描述线程协作的两个不同方面：

- Shuffle Mask（Participation Contract）：定义参与当前 Collective Operation 的线程集合。
- Shuffle Width（Communication Topology）：定义 Warp 内逻辑通信区域的划分与 Lane 寻址规则。

对于同步 Shuffle 操作，调用线程自身必须包含在对应 Mask 中；Mask 中所有尚未退出的线程都必须执行相应的 Shuffle 并使用相同的 Mask；同时被读取的 Source Lane 必须有效参与该操作。

Subwarp 是软件层面的逻辑协作单元，不是独立的硬件调度单元，不同 Subwarp 拥有独立的 Shuffle Mask 和计算状态，也共享 Warp 的 SIMT 指令发射机制。

### 2.3 协作式计算

在 One Subwarp per Row 架构下，同一 Subwarp 内的 $G$ 个 Lane 共同负责同一行 Query 的注意力计算，但 QK 与 PV 两个阶段计算依赖结构不同，采用不同的并行划分策略：

#### QK 阶段：Reduction Dimension Partitioning

在计算注意力分数 $`s = \sum_{d=0}^{D-1} q_d k_d`$ 时，Head Dim $D$ 是累加归约维度。FAv1 将 $D$ 均匀划分给同组内的 $G$ 个 Lane，使原本的单线程串行累加拆分为**并行的局部累加**与组内归约：

1. 局部点积：组内第 $l$ 个 Lane 仅负责计算满足 $d \bmod G = l$ 的维度分片：

   $`\displaystyle a_l = \sum_{\substack{0 \leq d < D \\ d \bmod G = l}} q_d k_d`$

2. 蝶形全归约：由于 $G$ 为 2 的整数次幂，各 Lane 通过 XOR Shuffle 依次与距离为 $G/2, G/4, \ldots, 1$ 的目标 Lane 交换数据。每轮通信使各 Lane 持有的聚合信息量翻倍，仅需 $`\log_2 G`$ 轮即可完成全归约，使组内所有 Lane 均获得完整的点积结果 $`s = \sum_{l=0}^{G-1} a_l`$，从而各自独立推进后续的 Online Softmax 与缩放计算。

#### PV 阶段：Output Dimension Partitioning

与 QK 阶段不同，在计算输出矩阵 $`O_d = \sum_c P_c V_{c,d}`$ 时，不同输出维度 $d$ 之间不存在累加依赖，因此 PV 阶段直接沿 Output Dimension 进行划分，将 $d \bmod G = l$ 的输出元素分配给对应的 Lane $l$ 独立维护：

- 独占数据所有权：每个输出元素 $`O_d`$ 自始至终仅由唯一一个 Lane 负责局部累加与 Online Softmax 缩放更新，组内无需跨线程归约通信。
- 无写竞争：由于各 Lane 写入的目标位置完全正交，写回 Global Memory 时无需使用 Atomic Operation。

### 2.4 共享内存布局分析

#### Bank 映射

FAv1 的 Subwarp Thread Mapping 使同组 Lane 沿 Head Dim 访问 $Q$ 的连续元素，改善了组内的 Shared Memory Bank 映射。但 Row-major Layout，在 $`D=64,\ G=8`$ 的情况下，不同 Subwarp 对应不同 Query Row，其相同的组内 Lane 仍然会访问映射到相同 Bank 的不同地址。因此，虽然 Subwarp 内部不存在 Bank Conflict，整个 Warp 仍然会产生 4-way Bank Conflict。

### 2.5 XOR Swizzle

#### Layout Transformation

**Swizzle** 是一种数据布局变换，通过重新建立 Logical Index 与 Physical Index 之间的映射关系，使数据的物理存储排布契合线程的并行访问模式，同时完全保留数据本身及其数学语义。

FAv1 采用 Subwarp Thread Mapping 后，虽然单个 Subwarp 内部的 Lane 能够访问不同的 Bank，但同一 Warp 内不同 Subwarp 之间仍存在 Bank Conflict。因此，XOR Swizzle 的核心设计目标是重新分配不同线程组所访问的 Bank Region，同时保持组内各 Lane 的相对 Bank Offset 不变。

#### 位域划分与 XOR 映射

在当前 $G=8$ 的线程映射下，每个 Warp 包含 4 个 Subwarp。因此可将 32 个 Shared Memory Banks 划分为 4 个逻辑 Bank Region，每个 Region 包含 8 个 Bank，从而将 5-bit Bank Index 拆分为两个独立位域：

| Bit Field         | Bits    | Meaning                                |
| ----------------- | ------- | -------------------------------------- |
| **Region ID**     | bit 4–3 | Bank Region 标识（区分不同组）         |
| **Region Offset** | bit 2–0 | Region 内部的相对偏移（区分组内 Lane） |

XOR Swizzle 仅对高位的 Region ID 进行异或置换，保持低位的 Region Offset 不变：

```math
d_{\mathrm{physical}} = d \oplus \big((r \mathbin{\&} 3) \ll 3\big)
```

该位运算由三个部分组成：

- **Row Mask（`r & 3`）**：提取 Query Row Index 的最低两位，得到当前行在物理 Warp 内对应的 Group ID（$`g \in \{0, 1, 2, 3\}`$）。
- **Left Shift（`<< 3`）**：将 Group ID 左移至 Bank Region 对应的位域（bit 4–3），以 8 个 Bank 为粒度构造置换掩码。
- **XOR Permutation**：对 Region ID 执行异或置换并保留低三位不变，既维持了组内各 Lane 的相对 Bank Offset，又保证同一 Warp 内不同 Group ID 映射至互不重叠的 Physical Region，从而彻底消除当前访问模式下的跨组 Bank Conflict。

XOR 的数学性质与通用映射见[附录 E](#e-xor-swizzle-的数学性质与推广)。

### 2.6 性能验证

#### 性能对比

| Metric                   | Causal V0 |   Causal V1 | Non-causal V0 | Non-causal V1 |
| ------------------------ | --------: | ----------: | ------------: | ------------: |
| CUDA Event Median (ms)   |    89.471 |  **25.418** |       174.097 |    **50.158** |
| NCU Kernel Duration (ms) |    90.096 |  **25.154** |       172.937 |    **49.607** |
| Effective TFLOP/s        |   0.04805 | **0.16914** |       0.04934 |   **0.17126** |
| Speedup                  |     1.00× |   **3.52×** |         1.00× |     **3.47×** |

总体来看，FAv1 在 Causal 与 Non-causal 两种模式下均取得了约 **3.5×** 的端到端加速，且两者的有效计算吞吐率依然保持高度一致（约 0.17 TFLOP/s）。这一性能跃升是在 Grid Size、Block Size 以及整体 Execution Model 均未改变的前提下，仅通过 CTA 内部的任务重组（One Subwarp per Row）与访存布局优化（XOR Swizzle）实现的。

#### 调度器分析

Warp 级负载均衡：Subwarp Cooperation 使 4 个 Warp 共同分担计算，Barrier Stall 从 **9.61 / 9.88**（Causal / Non-causal）下降至 **0.16 / 0.10**。在 Active Warps 不变的前提下，Eligible Warps 从 **0.08** 提升至 **0.14**，Issue Active 从 **7.85% / 7.87%** 增至 **13.71% / 13.82%**——验证了改善 Warp 就绪度即可有效提升 Warp 级并行效率。

Lane 级算力释放：One Subwarp per Row 解决了 Lane Underutilization 问题。平均 Active Threads 从 **15.91 / 16.22** 提升至 **31.91 / 32.00**，Predicated-on Threads 从 **10.12 / 10.15** 升至 **29.12 / 29.19**。

### 2.7 编译器与局部内存分析

#### Register 与 Local Memory

**Thread-private** 描述数据的可见性，而 Register 与 Local Memory 决定其物理存储位置——线程私有变量并不必然驻留在寄存器中：

| Property             | Register                     | Local Memory                   |
| -------------------- | ---------------------------- | ------------------------------ |
| **Visibility**       | Thread-private               | Thread-private                 |
| **Physical Storage** | SM Register File             | Device Memory（经 L1/L2 缓存） |
| **Addressing**       | Register Operand（静态编号） | Memory Address（动态寻址）     |
| **Resource Cost**    | Register Pressure            | Memory Bandwidth & Latency     |

由于 GPU 寄存器不支持运行时动态数组索引，编译器会按以下两条路径处理线程私有数组：

- Scalarization：通过 Constant Propagation、Loop Unrolling 与 Predication 将数组元素展开为独立标量，分配至寄存器。
- Local Allocation：无法消除动态索引时，将其分配至可寻址的 Local Memory（线程私有栈帧）。

#### FAv1 局部内存分析

FAv0 与 FAv1 均使用线程私有数组 `scores[32]` 暂存当前 Tile 的注意力分数。引入 Subwarp Cooperation 后，FAv1 中每个 Lane 均持有完整副本，使每行的逻辑存储扩大为原来的 $G$ 倍。

PTX 给出编译中间阶段的分配，SASS 显示最终生成的访存指令，NCU 统计运行时的 Local Load/Store Sectors。编译流程和检查命令见[附录 C](#c-编译产物与-sass-检查)。

| Evidence                     |    FAv0 |       FAv1 |
| ---------------------------- | ------: | ---------: |
| **PTX Local Allocation**     |   128 B |      128 B |
| **Registers / Thread**       |      70 |         72 |
| **Stack Frame**              |     0 B |      128 B |
| **Spill Loads / Stores**     | 0 / 0 B |    0 / 0 B |
| **SASS `LDL` / `STL` Count** |   0 / 0 |    57 / 33 |
| **Local Load Sectors**       |       0 | 98,432,804 |
| **Local Store Sectors**      |       0 | 67,108,864 |

**标量化分歧**：两版的 PTX 都声明了 128 B `.local`。最终 SASS 中，FAv0 的分数由寄存器保存，Stack Frame 为 0 B。FAv1 保留了 128 B 栈帧，在 QK、Softmax 和 PV 阶段都有 `LDL` 或 `STL` 指令。

**隐性带宽开销**：虽然 FAv1 的 Spill 为 0，但未标量化的局部数组在运行时产生了可观的 L1/TEX 局部内存流量。

### 2.8 从 CTA 内分工到 CTA 任务划分

FAv1 通过 Subwarp Cooperation 与 XOR Swizzle 重组了 CTA 内部的计算协作与 Shared Memory Layout，但沿用了 **One CTA per Head** 与 **KV-Outer Execution Model**。这一执行模型仍受限于三个结构性瓶颈：

- Grid 级并行度受限：Grid Size 严格绑定 Attention Head 数量，导致独立 CTA 数量不足，难以填满 GPU 的计算资源。
- 中间状态反复读写：外层遍历 KV Tile 使不同 Q Tile 交替参与计算，迫使 Online Softmax State（$m, l, O$）在每次 Tile 迭代后反复写回并重新读取 Global Memory。
- 线程私有状态冗余：每个 Lane 均维护完整的 Score Array 副本，造成私有存储与局部内存开销。

FAv1 解决了 CTA 内部的执行效率，却未改变单个 CTA 所承担的任务边界：

| Design Level           | Core Question                   | Optimization Scope                                          |
| ---------------------- | ------------------------------- | ----------------------------------------------------------- |
| Intra-CTA Mapping      | 一个任务应该由哪些线程协作完成  | FAv1 核心：Subwarp 协作、访存布局与消除 Bank Conflict       |
| CTA Task Decomposition | 一个 CTA 应该负责多大范围的任务 | FAv2 核心：切分任务粒度、扩大 Grid 并行度与延长数据驻留周期 |

从 Intra-CTA Optimization 转向 Task Decomposition & Data Lifetime Optimization，当 CTA 的任务粒度收敛至单个 Q Tile（**Q-Outer**）时，整个数据流将发生重构：

- 提升 Grid 级并行度：独立的 CTA 数量按 Q Tile 数量成倍扩大，打破 Head 数量对 Grid Size 的限制。
- 延长核心状态生命周期：固定的 Query Data 可在整个计算过程中持续复用；Online Softmax State（$m, l, O$）也能够驻留在片上资源中，随着 KV Tile 的遍历**原地**迭代更新，消除与 Global Memory 之间的往返读写，同时重新划分数据的所有权与存储位置。

## 3. FAv2 — 算法与执行模型优化

### 3.1 循环顺序变换与状态生命周期

#### Loop Interchange

循环换序（Loop Interchange） 不仅改变计算任务的遍历顺序，还会重构数据的复用方式、中间状态的生命周期以及任务的划分粒度：

- **KV-Outer Execution Model**：固定当前 K/V Tile，依次遍历并更新不同的 Q Tile。当计算离开某个 Q Tile 时，其完整的 Attention 尚未结束，因此必须将中间状态写回外部存储，并在下一轮 K/V Tile 到来时重新恢复。
- **Q-Outer Execution Model**：固定当前 Q Tile，依次遍历其所需的全部 K/V Tile，使单个 CTA 能够在一个完整生命周期内彻底完成对应 Q Tile 的 Attention 计算。

| Execution Model | CTA Ownership | Reused Data | Intermediate State |
|---|---|---|---|
| KV-Outer | One Head | K/V Tile | Global Memory |
| Q-Outer | One Q Tile | Q Tile | CTA-local State |

#### Task Granularity

KV-Outer 与 Q-Outer 的另一核心差异在于单个 CTA 的任务粒度：

- **FAv1（One CTA per Head）**：$`G_{\mathrm{V1}} = BH`$
- **FAv2（One CTA per Q Tile）**：$`G_{\mathrm{V2}} = BH \left\lceil \frac{N}{B_Q} \right\rceil`$

由此，Grid Size 的扩展倍数为：$`\frac{G_{\mathrm{V2}}}{G_{\mathrm{V1}}} = \left\lceil \frac{N}{B_Q} \right\rceil`$

在当前 $`B=4, H=8, N=1024, B_Q=16`$ 的配置下，Grid Size 从 **32** 跃升至 **2048**，独立 CTA 数量扩大了 **64 倍**。在不改变 Attention 数学语义的前提下，缩小任务粒度大幅增加了 GPU 可调度的独立任务数量，从根本上解决了
Grid-Level Parallelism 不足的瓶颈。

#### State Lifetime

对于每个 Query Row，Online Softmax 需要维护两个标量状态（$m, l$）以及包含 $D$ 个分量的 Output State。在 FP32 精度下，单行对应的独立逻辑状态容量为：$`S_{\mathrm{row}} = (D + 2)\,\mathrm{sizeof}(\mathrm{float}) = 4(D + 2)`$

随着执行模型从 KV-Outer 演进为 Q-Outer，单个 CTA 任务的逻辑状态规模按比例缩减：

- **KV-Outer（单 Head 覆盖全部 $N$ 行）**：$`S_{\mathrm{V1}} = 4N(D + 2)`$
- **Q-Outer（单 CTA 仅维护当前 $`B_Q`$ 行）**：$`S_{\mathrm{V2}} = 4B_Q(D + 2)`$

两者的单任务逻辑状态容量之比为 $`\frac{S_{\mathrm{V1}}}{S_{\mathrm{V2}}} = \frac{N}{B_Q}`$。FAv2 并没有减少 Attention 所需的总数学状态量，而是通过 Task Decomposition 将单任务生命周期内需维护的状态范围缩小了 64 倍，使其能够常驻于片上寄存器中。Loop Interchange 改变了数据的复用方式与状态生命周期，Task Decomposition 改变了独立任务数量与单任务状态规模。

### 3.2 持久化在线 Softmax

#### State Invariant

FAv1 保存的是已归一化的中间输出 $O$，因此在每次 KV Tile 更新时都必须先恢复历史加权和、完成累加后再重新归一化。FAv2 引入未归一化的加权累加状态 $U = lO$。对于已处理过的可见 Key 集合 $S$，始终维护以下状态不变量（State Invariant）：

```math
\begin{aligned}
m &= \max_{j \in S} s_j \\
l &= \sum_{j \in S} e^{s_j - m} \\
U &= \sum_{j \in S} e^{s_j - m} V_j
\end{aligned}
```

其中，$m$ 为当前指数计算的参考基准，$l$ 为该基准下的权重总量，$U$ 为该基准下的未归一化加权输出。仅需维护这三个状态，即可完整保留后续 Attention 计算所需的全部历史信息，无需存储历史 Score 或 Softmax Weight。

#### Online State Update

设当前待处理的 KV Tile 对应的可见 Key 集合为 $T$，首先合并历史最大值与当前 Tile 的最大值，得到新的参考基准：

```math
m' = \max\left(m, \max_{j \in T} s_j\right)
```

对历史 Score，其指数权重满足缩放关系 $`e^{s_j - m'} = e^{m - m'} e^{s_j - m}`$。定义 **Rescaling Factor** 为 $\alpha = e^{m - m'}$，则历史状态 $l$ 与 $U$ 均可通过乘以同一个标量 $\alpha$ 直接转换至新的指数基准（即 $`l_{\mathrm{history}}' = \alpha l`$，$`U_{\mathrm{history}}' = \alpha U`$）。

对当前 Tile，直接基于更新后的基准 $m'$ 计算局部权重 $`w_j = e^{s_j - m'}\ (j \in T)`$，并将历史状态与当前 Tile 的贡献合并：

```math
\begin{aligned}
l' &= \alpha l + \sum_{j \in T} w_j \\
U' &= \alpha U + \sum_{j \in T} w_j V_j
\end{aligned}
```

更新后的状态 $(m', l', U')$ 满足 Online Softmax State Invariant。计算初始化为 $`m = -\infty,\ l = 0,\ U = \mathbf{0}`$；对于完全不可见的 KV Tile（$T = \varnothing$），直接跳过状态更新。

#### Delayed Normalization

FAv1 与 FAv2 在状态维护方式上的核心差异对比如下：

| Property | FAv1 | FAv2 |
|---|---|---|
| **Maintained State** | Normalized State $(m, l, O)$ | Unnormalized State $(m, l, U)$ |
| **Output State** | $O$ | $U = lO$ |
| **Historical Rescaling** | $\alpha l O$ | $\alpha U$ |
| **Normalization Timing** | 每个有效 KV Tile 结束时 | 所有 KV Tile 遍历结束后 |
| **State Lifetime** | 跨循环保存与恢复 | CTA 内持续驻留与累加 |

在 Q-Outer Execution Model 下，单个 CTA 完整覆盖对应 Q Tile 的整个计算生命周期，因此可以在片上持续累加未归一化状态 $U$，直到遍历完全部可见 KV Tile 后再执行唯一一次最终归一化：$O = \frac{U}{l}$

对于需要处理 $`T_K`$ 个 KV Tile 的 Query Row，输出分量的逻辑除法归一化次数从 $`DT_K`$ 降低至 $D$。这种 **Delayed Normalization（延迟归一化）** 消除了迭代过程中的反复反归一化与归一化操作，使 Output State 能够高效常驻于寄存器中持续累加。

### 3.3 IO 成本的数学模型

#### Model Definition

首先考虑单个 Attention Head 的 Non-causal Attention，统计 FP32 精度下显式 Global Memory Access 对应的逻辑字节数：

| Symbol | Meaning |
|---|---|
| $N$ | Sequence Length |
| $D$ | Head Dimension |
| $`B_Q, B_K`$ | Q 与 K/V Tile Size |
| $`T_Q = \lceil N/B_Q \rceil`$ | Q Tile Count |
| $`T_K = \lceil N/B_K \rceil`$ | K/V Tile Count |
| $G$ | Threads per Subwarp |
| $M = 4ND$ | 单个完整 Q/K/V/O Tensor 的字节数（满足 $M = DR$） |
| $R = 4N$ | 所有 Query Row 的一份标量状态大小 |

#### Input IO Model

- **KV-Outer（FAv1）**：固定当前 K/V Tile 并遍历全部 Q Tile，因此 K/V 各自仅需读取一次，而完整 Q 矩阵会被重复扫描 $`T_K`$ 次，输入读取量为 $`IO_{\mathrm{V1,input}} = (T_K + 2)M`$。
- **Q-Outer（FAv2）**：固定当前 Q Tile 并遍历全部 K/V Tile，因此各 CTA 合起来仅读取一次完整 Q，但每个 CTA 都需独立扫描完整的 K/V，输入读取量为 $`IO_{\mathrm{V2,input}} = (2T_Q + 1)M`$。

仅考虑输入数据时，Q-Outer 具有更低读取成本的条件为 $`2T_Q < T_K + 1`$。对于足够长的序列（忽略取整与常数项，即 $`2\frac{N}{B_Q} < \frac{N}{B_K}`$），可化简为：

```math
B_Q > 2B_K
```

#### Intermediate State IO Model

除了输入张量，两种执行模型在中间状态的外部访存上存在显著差异：

1. **FAv1（KV-Outer）**：每轮 K/V Tile 计算结束后均需将部分输出写回 Global Memory，且除首轮外均需重新读取历史输出，对应的输出读写量为 $`IO_{O,\mathrm{V1}} = (2T_K - 1)M`$；对于 Online Softmax 的标量状态 $m, l$，每轮由 Group Leader 写回一次，后续各轮由组内 $G$ 个 Lane 分别读取，其访问量为 $`IO_{m/l,\mathrm{V1}} = 2[T_K + G(T_K - 1)]R`$。
2. **FAv2（Q-Outer）**：借助 Persistent Online Softmax，所有中间状态均常驻于同一个 CTA 的生命周期内，最终仅需写回一次完整输出（$`IO_{O,\mathrm{V2}} = M`$，$`IO_{m/l,\mathrm{V2}} = 0`$）。

将 Input、Output 与 Softmax State 的显式访存量合并，得到两者的总逻辑 IO 模型：

```math
\begin{aligned}
IO_{\mathrm{V1}} &= (3T_K + 1)M + 2[(G + 1)T_K - G]R \\
IO_{\mathrm{V2}} &= (2T_Q + 2)M
\end{aligned}
```

#### IO Break-even Condition

令 $`IO_{\mathrm{V2}} < IO_{\mathrm{V1}}`$ 并利用 $R/M = 1/D$，可得 Q-Outer 具有更低总逻辑 IO 成本的精确条件为 $`2T_Q < 3T_K - 1 + \frac{2[(G+1)T_K - G]}{D}`$。在长序列近似下，临界条件收敛为：

```math
\frac{B_Q}{B_K} > \frac{2}{3 + \frac{2(G+1)}{D}}
```

不同 IO 统计范围对应的长序列近似临界条件对比如下：

| IO Model Scope | Q-Outer Break-even Condition |
|---|---|
| **Q/K/V Only** | $`B_Q > 2B_K`$ |
| **Input + Output** | $`B_Q > \frac{2}{3}B_K`$ |
| **Complete Explicit IO** | $`\frac{B_Q}{B_K} > \frac{2}{3 + 2(G+1)/D}`$ |

可见，当 $`B_Q = B_K`$ 且存在多个 Tile 时，若仅统计输入访存，KV-Outer 看似占优；但纳入中间状态的反复读写，Q-Outer 反而具备更低的总逻辑 IO。

#### Tile Size 与数据复用

当前实验配置下 FAv2 的总逻辑 IO 增加了约 22.9%，但其访存结构发生了本质改善：**中间状态的频繁读写被完全消除，转化为跨 CTA 的只读 K/V 数据扫描**。

在参数权衡上，KV-Outer 依赖增大 $`B_K`$ 来减少 Q 的重复读取与状态更新轮次；而 Q-Outer 则依赖增大 $`B_Q`$ 来压缩独立 CTA 对完整 K/V 的重复扫描次数。然而，扩大 Tile Size 会直接推高片上 Shared Memory 占用（单缓冲 FP32 下的容量需求为 $`S_{\mathrm{shared}} = 4D(B_Q + 2B_K)`$），同时增大 $`B_Q`$ 还会减少 Grid Size 并增加单 CTA 维护的逻辑状态规模。因此，Tile Size 的选择必须在 Task Granularity、Data Reuse 与 Hardware Resource Constraints 之间取得平衡。

#### Logical IO 与 Physical Memory Traffic

硬件合并与缓存命中：同 Warp 内多个 Lane 对相邻地址的访问会被硬件合并，而不同 CTA 对相同 K/V 数据的重复读取也极易命中 L2 Cache，因此逻辑 IO 不等于实际的物理 DRAM Traffic。

### 3.4 分布式分数与协作式 Softmax

#### Distributed Score Ownership

FAv1 虽然采用 Subwarp Cooperation 完成 QK 计算，但每个 Lane 仍保存完整的 Score Array，导致同一 Query Row 的注意力分数在组内存在 $G$ 份冗余副本。

FAv2 进一步解耦了 Computation Ownership（计算所有权） 与 Storage Ownership（存储所有权）：一个结果可以由多个线程协作算出，但计算完成后仅由指定线程负责保存。设 KV Tile 中的 Score Index 为 $c$，Subwarp Size 为 $G$，可将其唯一拆分为 $c = g + Gk$：

```math
g = c \bmod G, \qquad k = \left\lfloor \frac{c}{G} \right\rfloor
```

其中，$g$ 表示该分数所属的 **Owner Lane**，$k$ 表示其在 Lane 内部的 **Local Slot**。这种 **Cyclic Distribution（循环分布）** 将完整的 Score Array 均匀分散至 Subwarp 内的各个 Lane。对于完整 Tile（且 $`G \mid B_K`$）：

| Property | FAv1 | FAv2 |
|---|---|---|
| Storage Ownership | Replicated（全量复制） | Distributed（循环分布） |
| Scores per Lane | $`B_K`$ | $`B_K / G`$ |
| Scores per Group | $`G B_K`$ | $`B_K`$ |

在 $`B_K = 32,\ G = 8`$ 的配置下，单个 Lane 需保存的 Score 数量由 **32** 锐减至 **4**。Distributed Storage 并未改变 Score 的数学计算量，而是通过明确数据所有权消除了冗余的线程私有状态，同时为编译器标量化与寄存器驻留创造了条件。

#### Cooperative Softmax

设 $`C_g`$ 为 Lane $g$ 所拥有的有效 Key 集合。由于每个 Lane 仅持有部分 Score，Tile 级别的 Softmax 统计必须分解为 **Lane-local Reduction** 与 **Subwarp-level Reduction** 两个层级：

1. 全局最大值归约：各 Lane 先在本地集合 $`C_g`$ 内求局部最大值，再通过组内 All-Reduce 合并得到整个 Tile 的最大值 $`m_T`$，进而更新统一指数基准 $`m' = \max(m, m_T)`$：

   $`\displaystyle m_T = \max_{g} \max_{c \in C_g} s_c`$

2. 局部权重计算与指数和归约：各 Lane 基于统一的 $m'$ 计算各自持有的未归一化权重 $`w_c = e^{s_c - m'}\ (c \in C_g)`$，随后再次通过组内 All-Reduce 汇总整个 Tile 的指数和增量 $\Delta l$：

   $`\displaystyle \Delta l = \sum_{g=0}^{G-1} \sum_{c \in C_g} e^{s_c - m'}`$

上述两次归约均直接通过 Warp Shuffle All-Reduce 完成，全程无需在任何 Lane 中重建完整的 Score Array。结合 Persistent Online Softmax 状态更新规则，即可得到新的归一化分母 $l' = \alpha l + \Delta l$。

#### Identity Element

在 Causal Attention 掩码裁剪或序列末尾的不完整 KV Tile 场景下，部分 Lane 拥有的有效集合 $`C_g`$ 可能为空（不持有任何有效 Score）。此时可利用对应归约算子的 **单位元（Identity Element）** 填充本地结果：**Maximum** = $-\infty$，**Summation** = $0$。

没有有效数据的 Lane 依然正常参与组内 All-Reduce 通信，其传入的单位元在数学上严格保持归约结果不变；若当前 Query Row 对应的整个 KV Tile 均不可见，则直接跳过本轮状态更新。

### 3.5 寄存器分块与 PV 循环换序

#### PV Loop Interchange

对于当前 KV Tile，其对未归一化输出状态的贡献为：

```math
\Delta U_d = \sum_{c=0}^{B_K-1} w_c V_{c,d}
```

其中 $c$ 为 Key Index，$d$ 为 Output Dimension。由于权重 $`w_c`$ 与输出维度 $d$ 无关，同一个权重可以被多个输出分量共享复用。在 Distributed Score Storage 下，每个 Lane 需通过 Warp Shuffle Broadcast 获取其他 Lane 所持有的权重。

针对 PV 阶段的累加过程，存在两种可选的循环嵌套顺序：

| Loop Order | Outer Loop | Inner Loop | Execution Pattern |
|---|---|---|---|
| Output-Outer | Output Dimension ($d$) | Key Index ($c$) | 每次完成单个输出分量的归约，随后重新遍历并广播全部权重以计算下一分量 |
| Key-Outer | Key Index ($c$) | Output Dimension ($d$) | 固定当前权重，单次广播后更新当前 Lane 负责的全部输出累加器 |

通过将循环顺序调整为 **Key-Outer**，单次 Shuffle Broadcast 传入的权重可直接复用于当前 Lane 维护的所有输出维度，显著扩大了单次跨线程通信的数据复用范围。

#### Communication Cost Model

设 Head Dimension $D$ 能够被 Subwarp Size $G$ 整除，则每个 Lane 负责的输出分量数量为 $L = \frac{D}{G}$。对于完整且可见的 KV Tile，两种循环顺序的逻辑广播步数分别为：

- **Output-Outer**：需为每个输出分量重复广播全部权重，即 $`C_{\mathrm{output}} = B_K \frac{D}{G}`$。
- **Key-Outer**：仅需为每个 Key 广播一次权重，即 $`C_{\mathrm{key}} = B_K`$。

两者的逻辑广播步数之比为：$`\frac{C_{\mathrm{output}}}{C_{\mathrm{key}}} = \frac{D}{G}`$

循环换序既不改变每个输出分量合并 Key 的顺序，也不减少 PV 阶段的数学计算量（FMA 次数保持不变），只是彻底消除了对相同权重的重复广播。

#### Register Tiling

采用 Key-Outer 策略要求每个 Lane 在整个循环中同时维护多个输出累加器。对于 Lane $g$，可将其负责的全部输出状态组织为一个逻辑 **Register Tile**：

```math
\mathbf{U}_g =
\begin{bmatrix}
U_g \\
U_{g+G} \\
\vdots \\
U_{g+(L-1)G}
\end{bmatrix}
```

针对每个 Key 的更新操作可统一表示为向量化的乘加形式：$`\mathbf{U}_g \leftarrow \mathbf{U}_g + w_c \mathbf{V}_{c,g}`$

在此结构下，同一个广播权重 $`w_c`$ 被多个输出分量并行复用，且各输出分量之间拥有相互独立的 Accumulation Chain。这种 **Register Tiling（寄存器分块）** 带来了两项核心收益：

- **Data Reuse（数据复用）**：大幅提升单次数据加载与跨线程广播所能支撑的算术计算量。
- **Instruction-Level Parallelism（指令级并行）**：多条相互独立的乘加累加链打破了单累加器的串行数据依赖，为编译器指令调度与延迟隐藏创造了充分空间。

更大的 Register Tile 也意味着更多的活跃状态（Live State），会直接推高 Register Pressure。因此，分块大小仍需结合 TLP、ILP 与目标架构的寄存器配额进行权衡——当前 FAv2 针对 $D=64$ 进行了专门的寄存器分块特化，其余受支持的 Head Dimension 则自动回退至 FAv1 实现。

### 3.6 性能与编译产物验证

#### 端到端性能基线对比（CUDA Event Benchmark）

沿用统一的正式 Release 对照实验配置（NVIDIA RTX 3060 Laptop GPU，SM 8.6，FP32，$`B=4,\ H=8,\ N=1024,\ D=64,\ B_Q=16,\ B_K=32`$），三个版本的端到端性能演进如下：

| Metric | FAv0 | FAv1 | FAv2 |
|---|---:|---:|---:|
| **Causal Latency (ms)** | 89.471 | 25.418 | **4.987** |
| **Non-causal Latency (ms)** | 174.097 | 50.158 | **9.759** |
| **Causal Effective TFLOP/s** | 0.048 | 0.169 | **0.862** |
| **Non-causal Effective TFLOP/s** | 0.049 | 0.171 | **0.880** |
| **Causal Speedup** | 1.00× | 3.52× | **17.94×** |
| **Non-causal Speedup** | 1.00× | 3.47× | **17.84×** |

#### 底层硬件与编译产物剖析（FAv1 vs. FAv2）

基于 Non-causal workload 采集的 Nsight Compute（NCU）硬件计数器与 `ptxas` 编译资源统计，从并行度、寄存器/局部内存以及访存流量三个维度综合对比如下：

| Category | Metric | FAv1 | FAv2 |
|---|---|---:|---:|
| **Parallelism & Occupancy** | Grid Size / Waves per SM | 32 / 0.27 | **2048 / 17.07** |
| | Theoretical / Achieved Occupancy | 33.33% / 8.95% | **33.33% / 32.81%** |
| | Active / Eligible Warps per Scheduler | 1.07 / 0.14 | **3.94 / 0.42** |
| | Issue Active / SM Throughput | 13.82% / 18.12% | **33.54% / 92.09%** |
| **Register & Local Memory** | Registers per Thread / Stack Frame | 72 / 128 B | **47 / 0 B** |
| | Spill Loads & Stores | 0 / 0 B | 0 / 0 B |
| | SASS `LDL` / `STL` Instruction Count | 57 / 33 | **0 / 0** |
| | Local Load / Store Sectors | 98,432,804 / 67,108,864 | **0 / 0** |
| **IO & Cache Traffic** | Logical IO (per Head / Workload) | 26.44 MiB / 846 MiB | 32.50 MiB / 1040 MiB |
| | Global Load / Store Sectors | 17,507,649 / 8,913,277 | 33,070,648 / **261,876** |
| | L2 Read Traffic / Read-sector Hit Rate | 843.00 MiB / 38.18% | 897.83 MiB / **97.14%** |
| | DRAM Read / Write Traffic | 523.29 MiB / 307.24 MiB | **24.65 MiB / 8.20 MiB** |

##### 核心发现与机制验证

- **Grid 级并行度释放**：Q-Outer Execution Model 将任务粒度缩小至单个 Q Tile，使独立 CTA 数量扩大 64 倍。在 Theoretical Occupancy 保持 33.33% 不变的情况下，Achieved Occupancy 跃升至 **32.81%**（接近理论上限），推动 SM Throughput 达到 **92.09%**。
- **局部内存彻底清零**：在 SM 8.6、Release、$D=64$ 构建下，Distributed Score Ownership、Compile-time Specialization 与 Register Tiling 使所有线程私有状态成功标量化并驻留于寄存器（单线程寄存器占用反而从 72 降至 **47**），最终生成的 SASS 指令彻底消除了 `LDL`/`STL`，运行时 Local Memory 访存完全归零。
- **逻辑 IO 与物理流量的剪刀差**：尽管 FAv2 的理论逻辑 IO 增加了约 22.9%，但实际物理 DRAM 总流量（读 + 写）却从 **830.53 MiB** 下降至 **32.84 MiB**（降幅 **96.0%**）。一方面，Persistent Online Softmax 消除了中间状态写回，使 Global Store Sectors 锐减约 97%；另一方面，多 CTA 并发扫描同一批只读 K/V 数据显著提升了跨 CTA 缓存复用，使 L2 Read-sector Hit Rate 上升至 **97.14%**。

#### 性能瓶颈迁移（Bottleneck Migration）

完成上述优化后，FAv2 已摆脱早期的并行度不足与显存带宽受限状态，性能瓶颈全面迁移至片上指令执行与共享内存资源约束（指标均基于 Non-causal workload）：

- **Occupancy 受限于 Shared Memory**：单 SM 的寄存器配额可支持多达 **10** 个 CTA，但 Shared Memory 容量将其驻留上限限制为 **4** 个 CTA（对应 33.33% Theoretical Occupancy）。
- **Compute-bound 特征显著**：当前 DRAM Throughput 仅为 **1.08%**，代表显存访存等待的 Long Scoreboard 极低（**0.39** Warp-cycles / Issue Cycle），而主要停顿集中在 **Short Scoreboard（6.34 Warp-cycles / Issue Cycle）**。结合 Source/SASS Mapping 可知，当前性能限制主要源于算术指令依赖等待、Shared Memory 访存延迟以及计算流水线吞吐。

## 附录

性能优化并不存在脱离问题规模、执行模型与硬件约束的最优解，从最初的 Baseline 到 FAv2，优化的过程并不是简单地叠加各种 Optimization Techniques，而是不断重新审视**计算任务**、**数据布局**、**状态生命周期**与**硬件执行模型**之间的关系。

数学建模帮助我们理解优化为什么可能有效，编译产物揭示优化最终如何被硬件实现，性能计数器则用于验证优化是否真正达到了预期。

在这个过程中，有三个值得长期保留的性能工程思想：

- **Amdahl's Law**：不仅要关注一个成本的绝对大小，还要关注它的相对占比。
- **Scaling Analysis**：不仅要关注成本当前的占比，还要关注它随问题规模变化的增长规律。
- **Bottleneck Migration**：不仅要关注优化前的瓶颈，还要关注优化后的瓶颈迁移。

### A. 数学符号

| 符号      | 含义                                                                                                                  |
| --------- | --------------------------------------------------------------------------------------------------------------------- |
| $B,H,N,D$ | Batch 数、Head 数、序列长度和 Head 维度                                                                               |
| $`B_Q,B_K`$ | Q tile 和 K/V tile 的行数                                                                                             |
| $`T_Q,T_K`$ | Q tile 和 K/V tile 的数量                                                                                             |
| $m,l,U,O$ | 当前最大分数、指数和、未归一化的加权 Value 和、归一化后的输出                                                         |
| $G,M,R$   | 在 IO 模型中分别表示每行的协作线程数、一个 head 内单个 $N\times D$ 张量的字节数、该 head 所有行的一份标量状态的字节数 |

### B. 正确性测试覆盖

通过[模块测试入口](test_flash_attention.sh)运行测试。测试以相同输入的 CPU reference 为基准，应用数值容限并检查输出是否有限。

| Test Category       | Validation Objective   |
| ------------------- | ---------------------- |
| Non-causal          | 完整归一化域           |
| Causal              | 可见域与 Mask 语义     |
| Small Sequence      | 实际行数小于 Tile Size |
| Tail Tile           | 非整除情况下的索引边界 |
| Multiple Batch/Head | Head Offset 与数据隔离 |
| N=1                 | 最小有效归一化域       |

### C. 编译产物与 SASS 检查

#### 编译流程

CUDA Kernel 从源码到机器指令经历多层 Lowering。

```math
\text{CUDA C++} \longrightarrow \text{PTX} \xrightarrow{\text{ptxas}} \text{SASS} \longrightarrow \text{GPU Execution}
```

PTX 是虚拟指令集，`ptxas` 针对目标架构分配寄存器、调度指令并生成 SASS。`.local` 声明描述 PTX 阶段的分配。检查运行时的 Local Memory 访问时，可以结合 Stack Frame、最终 SASS 的访存指令和 NCU Sector 计数。

#### 分析工具

| Tool                                                               | Purpose                                  |
| ------------------------------------------------------------------ | ---------------------------------------- |
| `nvcc -Xptxas=-v` / `--resource-usage`                             | 查看编译阶段的寄存器、栈帧与 Spill 统计  |
| `cuobjdump --dump-ptx` / `--dump-sass`                             | 从二进制中提取 PTX 与最终 SASS 机器指令  |
| `ncu --import "$rep" --page source --print-source cuda,sass --csv` | 离线导出 CUDA 源码与 SASS 指令的映射关系 |

### D. Subwarp 线程索引与 Shuffle Mask

#### 线程索引拆分

设 CTA 内线程索引为 $t$，Group Size 为 $G$：

| Index                | Expression                  | Range ($T=128, G=8$) | 含义与作用                                                                                |
| -------------------- | --------------------------- | -------------------- | ----------------------------------------------------------------------------------------- |
| Query Row Index      | $r = \lfloor t / G \rfloor$ | $`[0, 15]`$            | 当前 $Q$ Tile 内的行索引，决定该线程归属并负责计算哪一行 Query                            |
| Group-local Lane     | $l = t \bmod G$             | $`[0, 7]`$             | Subwarp 内的局部线程索引，用于划分 Head / Output 维度的分片负载                           |
| Warp-local Lane      | $w = t \bmod 32$            | $`[0, 31]`$            | 线程在所属物理 Warp 内的物理 Lane 索引                                                    |
| Group ID within Warp | $g = \lfloor w / G \rfloor$ | $`[0, 3]`$             | 当前 Subwarp 在物理 Warp 内的组索引                                                       |
| Group Base           | $b = gG$                    | $`\{0, 8, 16, 24\}`$   | 当前 Subwarp 在物理 Warp 内的起始 Lane 偏移量，确定组内 Warp Shuffle 通信的掩码与对齐基准 |

Query Row Index 是 CTA-local Index，而 Group Base 和 Shuffle Mask 均基于 Warp-local Index。

#### Shuffle Mask 构造

Shuffle Mask 是一个 32-bit Bitmask，每个 Bit 对应物理 Warp 内的一个 Lane。对于包含 $G$ 个连续 Lane、起始偏移为 $b$ 的 Subwarp，其 Shuffle Mask 为：$M = (2^G - 1) \ll b$

同一 Warp 内各 Subwarp 的 Shuffle Mask 两两不相交（$`M_i \land M_j = 0,\ i \ne j`$），且所有组的按位或并集覆盖整个 Warp（$`\bigvee_{g} M_g = \texttt{0xFFFFFFFF}`$），从而确保各 Subwarp 在执行 Warp Shuffle 指令时实现严格的通信隔离。

### E. XOR Swizzle 的数学性质与推广

#### XOR 的数学性质

选择按位异或（XOR）作为置换算子，源于其以下四项数学性质：

- 双射性（Bijectivity）：对于固定掩码，不同输入索引严格映射到唯一的输出索引，不会引发元素覆盖或数据丢失。
- 自逆性（Self-inverse）：满足 $(x \oplus m) \oplus m = x$，正向写入与逆向读取可直接复用完全相同的地址变换逻辑。
- 位域局部性（Bit-field Locality）：按位异或不会产生进位，仅翻转掩码指定的比特位，不会干扰或污染相邻地址位域。
- 容量保持（Storage-preserving）：只要存储空间覆盖完整的置换域，XOR 仅重排元素顺序，无需引入额外的 Padding 内存开销。

#### 通用 XOR Swizzle 模型

对紧凑的行主序 FP32 布局，要求 Head Dimension 满足 $D\bmod 32=0$。这样每行都由完整的 32 元素区间组成，各行的起点也映射到同一个 Bank。

设 Warp Size 与 Shared Memory Bank Count 均为 32，且 Group Size $G$ 为 2 的整数次幂（$G \mid 32$），则每个 Warp 内的线程组数量为 $R = 32 / G$，其中 Region ID 占用 $`\log_2 R`$ bits，Region Offset 占用 $`\log_2 G`$ bits。可将 XOR Swizzle 推广为通用形式：

```math
d_{\mathrm{physical}} = d \oplus \left[\left(r \mathbin{\&} \left(\frac{32}{G} - 1\right)\right) \ll \log_2 G\right]
```
