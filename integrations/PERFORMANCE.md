# From Kernel Speedup to End-to-End Inference Performance

## Where Did the 11.94× Speedup Go?

单 Token Decode，KV 长度 2048。将一次 Attention 从 **252.75 μs** 缩短到 **21.17 μs**，四层 Decoder 每步能省多少时间？

按四层粗估，约 **926 μs**。另一次模型追踪中，四层 Attention 的 GPU 活跃时间确实少了 **922 μs**，但从首个 Kernel 开始到末个 Kernel 结束，窗口反而长了 **887 μs**。

关键在于 **Attention 完成时，下一项工作准备好了吗？**

![图 2，按算子、GPU 时间线和应用三个边界比较 C1 与 S32。Attention 活跃时间缩短，完整请求未见相应收益。](assets/performance/02-speedup-propagation.svg)

*图 2 · 各行取 C1 与 S32 的耗时中位数之比，大于 1 表示 S32 更快。算子为批均 Event 时间，应用为含 Stream 同步的完成延迟。三组分别测量，不能逐行推算损耗。*

**算子口径**　C1 为单 Warp 的 C1-V2，S32 为 32 分区 Split-KV，含 Merge。11.94× 来自普通提交下的 CUDA Event 计时，每批 32 次调用，取 32 个批均值的中位数。

**实验环境**　WSL2，RTX 3060 Laptop GPU（SM86，6 GiB），CUDA 12.4，PyTorch 2.6.0+cu124。单请求、单 Stream、FP32，四层随机权重 Decoder，Hidden Size 256，MHA，4 个头，每头 64 维，静态 KV Cache，容量 2048。

[I · 算子并行化](#operator) · [II · 追踪加速收益](#propagation) · [III · 请求成本](#request) · [IV · 同步干预](#intervention)

<a id="operator"></a>

## Part I · 算子并行化

### 1. 单 Token Decode 的并行度从哪里来？

Prefill 可以沿 Query 行分配线程块。Decode 每个头只有一行 Query，仍要遍历全部有效历史。

设头数为 $H$，头维度为 $D$，有效 KV 长度 $L$ 包含当前位置。每头计算 $L$ 个点积和一次 Value 加权和。按一次 FMA 计两次运算，忽略指数、归约和缩放，单层主项为

```math
F \approx 2HLD+2HLD=4HLD.
```

FP32 下，每个 K、V 元素各读一次的逻辑数据量为

```math
M_{\mathrm{KV}}=2HLD\cdot4\ \mathrm{bytes},
\qquad
AI_{\mathrm{logical}}\approx\frac{F}{M_{\mathrm{KV}}}=0.5\ \mathrm{FLOP/byte}.
```

代入 $H=4,D=64,L=2048$，得到约 210 万 FLOP 和 4 MiB 的逻辑 KV 读取量。Roofline 时间下界则取决于峰值算力、峰值带宽和**实际 DRAM 流量**。

```math
T\geq\max\left(\frac{F}{P_{\mathrm{peak}}},
\frac{M_{\mathrm{DRAM}}}{BW_{\mathrm{peak}}}\right).
```

缓存命中、重复读取及额外访存都会改变 $M_{\mathrm{DRAM}}$。4 MiB 除以耗时只给出逻辑有效带宽。工作集超过本机 3 MiB L2 也不足以证明缓存抖动。

**相同的理论 Occupancy，不同的执行时间。** 同一形状下，早期 CUDA Graph 批测中 C1-V1 和 C1-V2 的理论上限均为 33.3%，耗时分别为 836.77 和 251.44 μs。V2 用寄存器一次处理四个位置，提供了交错加载与归约的机会。实际指令并行度未测。

[单 Warp Decode](../flash_attention/flash_attention_decode.cu) 每头一个线程块，整个 Grid 只有四个块。要让更多 SM 分担同一份历史，可以沿 $L$ 切分。

### 2. Split-KV 怎样用额外工作换取并行度？

记 $s_i=\mathbf q^\top\mathbf k_i/\sqrt{D}$。将 $L$ 个位置分成 $S$ 段，从零编号，第 $j$ 段为 $P_j=[\lfloor jL/S\rfloor,\lfloor(j+1)L/S\rfloor)$。每个非空分区保存局部最大值、指数和及未归一化向量。

```math
m_j=\max_{i\in P_j}s_i,\qquad
\ell_j=\sum_{i\in P_j}e^{s_i-m_j},\qquad
\mathbf u_j=\sum_{i\in P_j}e^{s_i-m_j}\mathbf v_i.
```

局部指数基准不同。取 $m=\max_j m_j$，将每段的分子、分母同时乘以 $w_j=e^{m_j-m}$，再统一归一化。

```math
\mathbf O=
\frac{\sum_j w_j\mathbf u_j}{\sum_j w_j\ell_j}.
```

当 $L\lt S$ 时，空分区写入 $(-\infty,0,\mathbf 0)$，Merge 显式将其权重置零。$L\geq1$ 保证至少一个非空分区。

[Split-KV](../flash_attention/flash_attention_splitkv.cu) 先提交 $HS$ 个 Partial 线程块，再在同一 Stream 提交 $H$ 个 Merge 线程块。取 $H=4,S=32$，Partial 有 128 个块。Workspace 先存向量，再存各段的 $(m_j,\ell_j)$。

```math
4HS(D+2)=33{,}792\ \mathrm{bytes}=33\ \mathrm{KiB}.
```

每层写一次、读一次，额外逻辑流量为 66 KiB。四层顺序复用同一块 Workspace。

![图 1，普通提交和 CUDA Graph 下不同 KV 长度的分区扫描，附独立阶段与完整路径计时。](assets/performance/01-partition-sweep.svg)

*图 1 · S=1 使用 C1，S≥2 使用完整 Split-KV。L=2048、S=32 时，普通提交下 Partial 和 Merge 分测为 17.29 和 5.86 μs，完整路径独立测得 21.17 μs。分测结果不能相加代替完整计时。*

对 $S\geq2$ 的完整路径，以每格中位数等权拟合。三项近似表示分区内工作、随分区数增长的归并成本和固定项。

```math
\widehat T(S,L)=\alpha\frac{L}{S}+\beta S+\gamma,\qquad
\frac{\partial\widehat T}{\partial S}=-\frac{\alpha L}{S^2}+\beta.
```

若 $\alpha,\beta>0$，连续模型的最小点为 $S^*=\sqrt{\alpha L/\beta}$。普通提交下，$L=32,128,2048$ 的实测最优采样点分别为 C1、16 分区和 32 分区。第一个点在拟合域外，最后一个已达扫描上界。

模型对拟合范围敏感。Graph 下仅拟合 $L\leq1024$ 时 RMSE 为 0.461 μs，扩至全部 16 个长度后为 4.636 μs，截距变为 −0.097 μs。因此不能将截距当作实测启动时间。调度波次与缓存行为的贡献仍待验证。

<a id="propagation"></a>

## Part II · 追踪加速收益

### 3. Amdahl 定律在哪一层成立？

固定 $L=2048$ 的单步 Decode。在同一份 Nsight Systems Trace 中，每条路径取四个窗口。Active 为窗口内目标 Kernel 执行区间的并集长度。

| 每步指标 | C1-V2（μs） | S32（μs） | C1 / S32 |
|---|---:|---:|---:|
| 四层 Attention Active | 992.233 | 70.166 | 14.141× |
| 其他 Kernel Active | 255.174 | 255.130 | 约 1× |
| Aggregate Kernel Active | 1247.388 | 324.932 | 3.839× |

各行分别取窗口中位数，分项中位数不必加和为总量中位数。

设基线 Active 为 $T_0$，其中 Attention 占比为 $f$。若其余工作的耗时保持不变，而 Attention 加速 $s$ 倍，则

```math
T_1=(1-f)T_0+\frac{fT_0}{s},\qquad
S_{\mathrm{active}}=\frac{T_0}{T_1}=\frac{1}{1-f+f/s}.
```

代入同一 Trace 的 $f=0.795448$ 和 $s=14.1412$，预测 **3.834×**，实测 **3.839×**。其余 Kernel 仍需约 255 μs。即使消除全部 Attention 时间，Active 加速上限也只有 $1/(1-f)\approx4.89$ 倍。

这是同一批样本的内部一致性检查。普通提交的 11.94× 不能替代 Trace 内的 $s$。要解释 Stream Span，还得看下一次 Kernel 何时开始。

### 4. 当 GPU 提前完成，谁决定下一步何时开始？

设同一 Stream 上两个 GPU 任务的执行时间为 $g,h$，Host 准备第二个任务需要 $d$。忽略额外调度开销。

同步时，Host 等第一项完成后才开始准备。异步模型假设准备工作与第一项同时开始，第二项必须等二者都完成。

```math
T_{\mathrm{sync}}=g+d+h,\qquad
T_{\mathrm{async}}=\max(g,d)+h.
```

两种模式的 $d$ 相同时，可隐藏时间为 $\min(g,d)$。若后续工作尚未入队，CUDA Event 区间也会包含提交间隙。

![图 3，归一化串行与异步模型，以及两个独立 GEMM 实验的平台段和拐点。](assets/performance/03-latency-hiding.svg)

*图 3 · 上图以 d 归一化。下图分两轮测量，每个尺寸取 24 轮中位数及四分位距。预测短线使用各模式实测的 Sleep 时长和单独测得的 GEMM 时间。*

#### 一次优化能传递多少？

把第一个 Kernel 从 $g_0$ 缩短到 $g_1$，保持 $d,h$ 不变，且 $g_0>g_1$。最终节省的时间为

```math
\Delta T=\max(g_0,d)-\max(g_1,d).
```

| Host 准备时间 | 第二个 Kernel 的启动时刻由谁决定 | 节省时间 $\Delta T$ |
|---|---|---|
| $d \leq g_1$ | 优化前后都由 GPU 决定 | $g_0-g_1$ |
| $g_1 \lt d \lt g_0$ | 从 GPU 完成时刻转为 Host 就绪时刻 | $g_0-d$ |
| $d \geq g_0$ | 优化前后都由 Host 决定 | $0$ |

局部收益传递比例为

```math
\eta=\frac{\Delta T}{g_0-g_1}
=\min\left(1,\max\left(0,\frac{g_0-d}{g_0-g_1}\right)\right).
```

该比例只描述固定 $d,h$ 的理想模型。Split-KV 多一次 Merge 提交，实际 Host 路径也可能改变。

#### 用两个 GEMM 找到平台

在两次 GEMM 间插入目标 2.4 ms 的 Host Sleep。第一组中，$g$ 从 73.73 增至 1064.96 μs，异步总时间从 2976.66 变为 2952.19 μs，符合 $g\lt d$ 时的时间平台。

第二组跨过拐点。首个 GEMM 为 2048 阶时，$g=2901.42$、$d=2519.93$、$h=433.62$，单位均为 μs。异步预测 3335.04 μs，实测 3363.33 μs。这个[受控实验](inference/benchmarks/diagnose_inference.py)检验了重叠机制，未标定 Decode 的 $d$。

### 5. 在 Output Projection 处寻找关键路径变化

输出投影依赖 Attention 的结果，但 CPU 可以提前提交。以 Attention 结束为基准，定义投影 Launch 的相对时刻。

```math
\delta_{\mathrm{start}}=
t_{\mathrm{projection\ API\ start}}-t_{\mathrm{attention\ GPU\ end}}.
```

同理定义 API 返回偏移 $\delta_{\mathrm{return}}$。S32 以 Merge 结束为基准，负值表示提前。

![图 4，首层 CPU Launch 与 GPU 执行的真实时间线。C1 的投影已提前提交，S32 的投影在 Merge 完成后才开始提交。](assets/performance/04-execution-timeline.svg)

*图 4 · 各窗口以首个 Attention Kernel 开始为零点。主图同标尺，右侧局部放大。时间戳来自 Nsight Systems，Kineto 仅核对算子顺序。*

首层 C1 的投影 API 提前 152.018 μs 返回，GPU 间隙为 1.865 μs。S32 的投影 API 在 Merge 完成后 12.629 μs 才开始，间隙为 36.427 μs。

每条路径共 16 次投影。C1 全部提前返回，S32 有 15 次滞后开始。这支持**局部关键路径迁移**的解释，即原先与 Attention 重叠的部分 Host 工作开始影响后继 Kernel 的启动。

对每个窗口，Span 从首个目标 Kernel 开始到末个结束，Gap 为其间没有目标 Kernel 执行的时间。

```math
T_{\mathrm{span}}=T_{\mathrm{active}}+T_{\mathrm{gap}}.
```

| 同一 Trace 的窗口汇总 | C1（μs） | S32（μs） | S32 − C1（μs） |
|---|---:|---:|---:|
| Kernel Active | 1247.388 | 324.932 | −922.456 |
| Stream Gap | 3603.994 | 5412.324 | +1808.330 |
| Stream Span | 4850.156 | 5737.256 | +887.100 |

末列为两组中位数之差。上式逐窗口成立，分别取中位数后不必精确相加。

**Active 减少了 922 μs，Gap 却增加了 1808 μs。** Gap 还可能包含拷贝和依赖等待，不能全部归因于 CPU，也不能据此判断整张 GPU 空闲。

<a id="request"></a>

## Part III · 从一次调用到完整请求

### 6. 一个请求到底包含多少工作？

设 Prompt 长度为 $P$，实际生成 $G\geq1$ 个 Token。[生成循环](inference/engine.py)用一次 Prefill 产生首个 Token，再执行 $G-1$ 次 Decode。最后一个 Token 仍为 Pending，未写入 KV，故最终提交长度为 $P+G-1$。

#### Prefill 吞吐量的峰值在哪里？

主测（Full）对九个 Prompt 长度各测 30 轮，仅投影末位 Logits。以完成延迟中位数（ms）做二次拟合，得到吞吐量（tokens/s）。

```math
T_p(P)=a+bP+cP^2,\qquad
Q(P)=\frac{1000P}{a+bP+cP^2}.
```

固定开销由更多 Token 分摊，投影及前馈网络的主计算量随长度线性增长，因果 Attention 的有效位置对数量随长度二次增长。三条拟合曲线的一次项系数均为负，不能将其解释为单个 Token 的实际成本。

```math
Q'(P)=1000\frac{T_p(P)-PT_p'(P)}{T_p(P)^2}
=\frac{1000(a-cP^2)}{(a+bP+cP^2)^2}.
```

在 $P>0$、$a,c>0$ 且延迟为正的区间，若 $P^*=\sqrt{a/c}$ 落在区间内，导数在该点由正变负。此时每个 Token 分摊的固定项 $a/P$ 恰好等于增长项 $cP$，线性系数 $b$ 不影响峰值位置。

![图 5，九个 Prompt 长度的 Prefill 完成延迟、二次拟合及由模型导出的吞吐量。](assets/performance/05-prefill-model.svg)

*图 5 · 横轴按长度的平方根安排间距，拟合变量仍为原始长度 P。空心标记表示实测，曲线由延迟模型导出。*

C1 与 S32 共享 Native Prefill Kernel，连续峰值均在约 1000 个 Token，采样最高点均为 1024。SDPA 的预测峰值为 1478.7，实测最高点却在 2048。要验证峰值位置，还需加密采样。

#### 最终 KV 长度相同，累计读取量可以相差近四倍

第 $j$ 次 Decode 可见 $L_j=P+j$ 个位置。

```math
\sum_{j=1}^{G-1}L_j
=(G-1)P+\frac{G(G-1)}{2}
=(G-1)\left(P+\frac G2\right).
```

当 $G>1$，平均有效长度为 $P+G/2$。以下两组请求的最终 KV 长度均为 2047。

| Prompt $P$ | 生成 $G$ | Decode 次数 | 平均有效长度 | 累计有效位置 |
|---:|---:|---:|---:|---:|
| 1984 | 64 | 63 | 2016 | 127,008 |
| 1792 | 256 | 255 | 1920 | 489,600 |

第二组平均每步读得更少，累计 Decode 逻辑 KV 读取量却是第一组的 **3.85 倍**。这个比值不含 Prefill，也不代表实际 DRAM 流量之比。

#### 独立计时为什么高估了 126 ms？

对 Full 的十个 KV 长度，按单步完成延迟中位数拟合 $T_d(L)=A+BL$，其中 $A$ 的单位为 ms，$B$ 为 ms/token。先忽略请求管理成本。

```math
\widehat T_{\mathrm{req}}
=T_p(P)+\sum_{j=1}^{G-1}T_d(P+j)
=T_p(P)+(G-1)A+B(G-1)\left(P+\frac G2\right).
```

取 $P=1792,G=256$。实测列为 Full 中完整请求的完成延迟中位数，残差为实测减预测，均在计算后舍入。

| Backend | 组合预测（ms） | 请求完成时间（ms） | 残差（ms） |
|---|---:|---:|---:|
| SDPA | 961.777 | 951.597 | −10.180 |
| C1 | 1062.551 | 936.505 | −126.046 |
| S32 | 1062.532 | 980.718 | −81.815 |

两条 Native 路径的预测几乎相同，实测中位数却相差 44.21 ms。同轮配对差的中位数为 38.41 ms（S32 较慢）。

[独立单步测量](inference/benchmarks/benchmark.py)在计时前构造历史，每次调用前后同步 Stream。连续生成复用请求，仍有逐 Token 的 Host 等待。**−126.046 ms 是组合预测残差**，同时受执行边界、拟合误差和时序波动影响，无法据此量化重叠收益。

另在同一次插桩调用内，记录首个 Token 在 Host 可用的时间 TTFT、相邻 Token 的间隔 ITL 和末次读取至 API 返回的收尾时间。

```math
T_{\mathrm{API}}=\mathrm{TTFT}+\sum_{i=1}^{G-1}\mathrm{ITL}_i+T_{\mathrm{finish}},
\qquad
\mathrm{TPOT}=\frac{\sum_i\mathrm{ITL}_i}{G-1}\quad(G>1).
```

这里的 API 时间止于函数返回，表中的完成时间还包括返回后的 Stream 同步。插桩记录内部可用时刻，接口仍一次性返回全部 Token。$G=1$ 时无 TPOT，零预算跳过 Prefill。

### 7. 两条延迟曲线的交点能用来切换 Backend 吗？

若 S32 固定成本更高、随长度增长更慢，两条拟合线的交点能否作为路由阈值？

令 $\Delta A=A_{\mathrm{S32}}-A_{\mathrm{C1}}$，$\Delta B=B_{\mathrm{C1}}-B_{\mathrm{S32}}$。令两条直线相等，在 $\Delta B\neq0$ 时得到

```math
L^*=\frac{\Delta A}{\Delta B},
\qquad
\frac{\partial L^*}{\partial\Delta B}
=-\frac{\Delta A}{(\Delta B)^2}.
```

Full 的 C1 和 S32 斜率分别为 0.31338 和 0.28075 μs/token，$R^2$ 仅为 0.405 和 0.292。长度增加 1000，拟合差值仅改变 32.6 μs。斜率差越接近零，交点对扰动越敏感。

![图 6，单步 Decode 的拟合交点在不同时间块中从负值移动到实测范围外。](assets/performance/06-crossover.svg)

*图 6 · Full 测十个长度，Repeat 测三个。上排横轴按平方根间距显示，拟合使用原始长度。下排按连续六轮分块重拟合，阴影为各自采样域。*

Full 和 Repeat 的整体交点为 1931.8 和 2021.9。分块后却出现 −512 和 2425，均超出可用长度范围。当前保留[显式 Backend 选择](inference/backends.py)。自动切换还需同一长度网格的独立复测和留出验证。

<a id="intervention"></a>

## Part IV · 用同步干预检验解释

### 8. 少等一次，等待会消失还是转移？

生产循环每步读取 Argmax 结果，下一步模型又检查输入 ID。若只延迟读取，Host 等待可能转移到输入校验。

[消融实验](inference/experiments/ablation.py)设置两个因素。$X$ 仅对身份核验通过的内部 Argmax Token 跳过重复范围检查。$Y$ 将结果暂存于 GPU，结束时一次性回传。下一步仍消费上一步的 Argmax Tensor。

| 路径 | 信任内部 Token | 延迟读取结果 | 生成 256 个 Token 时的标量读取 | 最终批量读取 |
|---|---|---|---:|---:|
| A · 生产基线 | 否 | 否 | 513 | 0 |
| B | 是 | 否 | 258 | 0 |
| C | 否 | 是 | 257 | 1 |
| D | 是 | 是 | 2 | 1 |

A 包含一次 Engine 输入检查、256 次模型输入检查和 256 次选词读取。D 保留两次 Prompt 检查，末尾回传 2 KiB 的 int64 结果。标量读取次数不等于 Stream 同步次数。

实验固定预算、无 EOS、无流式返回。A-control 在实验包装中关闭两个因素，用于检查包装开销。120 组验证共对照 9,165 步 Logits，同一 Backend 内各变体最大差异为零。

#### 两个改动为什么值得一起测？

令 $T_v$ 为变体 $v$ 的请求完成时间（ms）。对同轮请求，比较 $Y$ 已开启和未开启时 $X$ 带来的节约。

```math
I=(T_C-T_D)-(T_A-T_B)=T_B+T_C-T_A-T_D.
```

$I>0$ 表示联合节约超过两项单独节约之和。$P=1792,G=256$ 时，主测 S32 的交互量中位数为 30.97 ms。改用 A-control 后降至 19.34 ms，95% 区间跨零。交互量对基线敏感。

### 9. 队列为什么在开头迅速增长，随后又回落？

用单服务台近似顺序执行。$W_n$ 为第 $n$ 项到达前的剩余服务时间，$g_n$ 为新增服务时间，$c_n$ 为相邻到达间隔。Lindley 递推为

```math
W_{n+1}=\max(0,W_n+g_n-c_n).
```

若服务时间 $g_n=g$、到达间隔 $c_n=c$ 恒定，且 $W_0\geq0$，则

```math
W_n=\max(0,W_0+n(g-c)).
```

当 $c>g$，积压在 $\lceil W_0/(c-g)\rceil$ 个到达间隔后耗尽。**提交节奏不变时，GPU 越快，越可能提前追上 Host。**

![图 7，C1 和 S32 在 A、D 两种路径中的未完成 Kernel 数量。D 早期出现高峰，随后回落。](assets/performance/07-queue-backlog.svg)

*图 7 · 短 Trace 使用 P=1792、G=16。以第一次 Decode 的 CPU 步骤开始为零点，包含尚未完成的 Prefill 工作。主图保留峰值，下方放大低计数区间。*

[时间线分析](tools/m074/timeline.py)在每次 Launch API 返回时，统计已返回的提交数减去已结束的目标 Kernel 数。阶梯线只在观测时更新。该估计对长短 Kernel 等权，既不能代入以时间为单位的 $W_n$，也不能当作硬件队列深度。

从 A 到 D，两条路径的 Stream 同步调用均由 33 次降至 3 次。C1-D 和 S32-D 的峰值分别为 276 和 249，四组路径的观测中位数均为 2。

| 下一次 Embedding Launch 返回相对上一次 Argmax 完成 | C1-D（μs） | S32-D（μs） |
|---|---:|---:|
| 第 1 次 Decode，承接 Prefill | −8652 | −6790 |
| 第 2 次 Decode | −5520 | −3425 |
| 第 3 次 Decode | −1510 | −358 |
| 第 4 次 Decode | +205 | +200 |

排除 Prefill 到首步的转换，14 次 Decode 间转换中，两条 D 路径各仅 2 次提前提交 Embedding。排除前三步后，S32-D 仍有 38/48 次投影在 Merge 完成后才开始提交。

#### 再看一次那 900 μs

取各自首个 Decode Kernel 到末次 Argmax 的窗口，按 15 次 Decode 均摊。

| 每步均摊（μs） | C1-D | S32-D | S32-D − C1-D |
|---|---:|---:|---:|
| Kernel Active | 1237.28 | 337.54 | −899.74 |
| Stream Gap | 3378.93 | 4279.99 | +901.06 |
| Stream Span | 4616.21 | 4617.53 | +1.32 |

在这次短 Trace 中，Active 节省的近 900 μs 几乎被新增 Gap 抵消。三行来自同一时间分解。投影和 Embedding 的提交时刻提供了额外的机制证据。

### 10. 减少同步，能否恢复 Split-KV 的相对优势？

回到无 Trace 插桩的长请求。$P=1792,G=256$ 时，主测 A 到 D 的配对节约中位数为 C1 **41.32 ms**、S32 **57.16 ms**。S32 相对 C1 改善了多少？

定义同轮差距 $\Delta_v=T_{\mathrm{C1},v}-T_{\mathrm{S32},v}$，正值表示 S32 更快。干预前后的差距变化为

```math
R=\Delta_D-\Delta_A
=(T_{\mathrm{S32},A}-T_{\mathrm{S32},D})
 -(T_{\mathrm{C1},A}-T_{\mathrm{C1},D}).

```

$R>0$ 表示 S32 相对改善。要在干预后领先，还需 $\Delta_D>0$。逐轮计算 $R$ 再取中位数，不能直接用两个节约中位数相减。

![图 8，联合改动节约的请求时间、交互效应和相对差距变化。两种 Prompt 长度均保留主测、复测和替代基线。](assets/performance/08-factorial-effects.svg)

*图 8 · Full 和 Repeat 分别为消融主测和复测。每组 24 轮。点为配对效应中位数，横线为 5,000 次配对 Bootstrap 的 95% 百分位区间（块长 1）。Control 仅在主测中替换 A。*

长 Prompt 的 Recovery 从主测的 +11.05 ms 降到复测的 +0.72 ms，换用 A-control 后为 −6.57 ms，三个区间均跨零。短 Prompt（P=31）复测为 −11.81 ms，区间为 [−25.10, −0.09] ms。独立采集次数有限，区间也受轮间相关性影响。

**联合干预能缩短部分请求，现有证据尚不支持它能稳定恢复 S32 的相对优势。**

## 结论与下一次实验

**判断局部加速能否传到请求端，先看关键路径上的后继工作能否提前开始。** 本次测量中，S32 缩短了 Attention 的执行时间，但投影经常尚未提交。减少 Host 读取让 CPU 在请求开头取得领先，后续积压又迅速回落。

下一步可固定单步 Decode 的形状、权重、输入、KV 长度和算法，分别对 C1、S32 比较 Eager 与 CUDA Graph。先验证输出和缓存状态，再检查投影提交间隙、GPU Span 及 Host 完成延迟是否同时改善。现有 Graph 数据只覆盖算子，完整 Decode 捕获仍待验证。

结论限于本机、单请求和当前模型。DRAM 流量、L2 命中、Warp 停顿及多请求服务表现仍待独立测量。

## 实验与复现索引

早期算子实验见[实验记录](EXPERIMENTS.md)。下表列出现行采集与分析入口。

| 图 | 数据范围 | 代码入口 |
|---|---|---|
| 1、2 | M07.3-C2/C3 分区扫描，含 Ordinary 和 Graph | [Native Benchmark](../flash_attention/benchmark_flash_attention_splitkv.cu) |
| 2、3、4 | M07.4-A.1 受控重叠、单步 Trace，另含 B 的分层测量 | [测量](tools/m074/measurement.py) · [投影时间线](tools/m074/projection.py) · [汇总](tools/m074/overview.py) |
| 5、6 | M07.4-B Full、Repeat 的完成时间及拟合 | [矩阵](tools/m074/matrix.py) · [敏感性](tools/m074/sensitivity.py) |
| 7、8 | M07.4-C 短 Trace 与固定预算消融 | [时间线](tools/m074/timeline.py) · [配对分析](tools/m074/factorial.py) |

**实验采集**　从仓库根目录执行。Smoke 需要 CUDA 与项目环境，只验证短流程。完整采集见[测量工具](tools/m074/__main__.py)的 `collect-a1`、`collect-b`、`collect-c` 阶段，需显式指定 `--full`。

```bash
.venv/bin/python -m unittest integrations.testing.test_shared integrations.tools.m074.test_tools
run=$(mktemp -d)
.venv/bin/python -B -m integrations.tools.m074 --stage smoke --output "$run/smoke"
```

**离线复算**　使用 Python 3.10+ 标准库，需对应的完整历史输入。原始数据保存在本地 `out/`，不随 Git 分发。Smoke 输出无法替代完整样本。图 3 的测量汇总未纳入旧版 prefill 和 repeat 两组可选输入。

```bash
run=$(mktemp -d)
base=out/integrations/inference
python3 -BS -m integrations.tools.m074 --stage matrix --input "$base/m074b" --output "$run/matrix"
python3 -BS -m integrations.tools.m074 --stage ablation --input "$base/m074c" --output "$run/ablation"
```

**发布图表**　仓库保留八份 SVG 和原有标准库分析、绘图工具。本文的专用排版脚本、字体环境记录和制图清单仅在本地归档。上述命令可复算矩阵和消融统计，不生成本文的八份 SVG。
