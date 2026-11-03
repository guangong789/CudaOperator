# Ampere：`cp.async` 与 Double Buffer

v5 使用 Double Buffer，数据搬运走常规的 `LDG → Register → STS` 路径。`sgemm_ampere` 从硬件异步拷贝的单缓冲版本开始，再加入双缓冲，保留 v0-v5 及其 Launcher。

## 单缓冲的 Tile 和输入限制

`sgemm/sgemm_ampere.cu` 计算 FP32 行主序 `C=A*B`，矩阵尺寸和 leading dimension 由运行时参数传入。

- 输出 Tile 为 64x64，K Tile 为 16；16x16 个线程，每线程计算 4x4 个输出。
- 一级存储中，A 的 64x16 Tile 和 B 的 16x64 Tile 都保持行主序，合计占用 8 KiB Shared Memory。
- 每线程为 A、B 各拷贝一段 16 字节数据，256 个线程覆盖两个 Tile，供后面的 FMA 使用。
- M/N 为 64 的正整数倍，K 为 16 的正整数倍；只处理完整 Tile，无尾块补零路径。
- 基地址需非空且按 16 字节对齐；`lda>=K`、`ldb/ldc>=N`，行跨度以 float 为单位，必须是 4 的倍数。`M/64` 不能超过 grid.y 上限 65535。
- Launcher 检查上述条件；调用方负责提供不同的 A/B/C 设备内存分配，容量覆盖各自的物理补齐范围。
- 仓库布局使用 `lda=K_PAD`、`ldb=ldc=N_PAD`，逻辑尺寸仍需满足 Tile 限制。编译目标要求 `sm_80` 及以上，低于该架构会报错，运行时使用兼容的 GPU。

## 单缓冲为什么先 wait，再做 CTA 同步

每线程发起 A、B 的两段 `cp.async`，用 `cp.async.commit_group` 将本线程尚未提交的拷贝收进一个 group，再用 `cp.async.wait_group 0` 等待本线程已提交的拷贝组全部完成。

计算会读取其他线程搬入 Shared Memory 的数据，因此 wait 后执行 `__syncthreads()`，让所有生产者在完成拷贝后汇合。算完当前 Tile，再做一次 CTA 同步，等所有 warp 读完后复用存储。

完成等待负责拷贝就绪，CTA Barrier 负责各线程读写阶段的汇合。提交 group、等待完成和 CTA 同步各有作用，相关指令见 [PTX/SASS 学习记录](NOTES_PTX.md)。

单缓冲按“拷贝完成 → 计算 → 复用”的顺序处理每个 K Tile，下一 Tile 的拷贝到下一轮才发起。计算使用 FP32 FMA。

## 双缓冲的两级存储

`launch_sgemm_ampere_double_buffer` 沿用单缓冲的输入限制、Tile 和线程映射，A/B 各有两个独立 stage。缓冲区的生命周期为：

1. 将 tile 0 预加载到 stage 0，提交 group，执行 `wait_group 0` 和 CTA Barrier。
2. 处理 tile t 时，只有在 `start+16<K` 的情况下，才向备用 stage 发起 tile t+1 的拷贝并提交。备用 stage 最初未被使用，之后由上一轮的 Barrier 释放。
3. 从已经完成拷贝的当前 stage 读取数据并执行 FMA，此时下一 Tile 的拷贝有机会继续推进。
4. 等待本线程的下一组拷贝，再执行 CTA Barrier：所有生产者完成下一 Tile，所有消费者读完当前 stage，之后复用旧 stage、读取下一 stage。
5. 切换 stage。最后一块不发起预取、不提交新 group，但仍保留计算后的 CTA Barrier。每线程最多有一个未完成的 group，所以 `wait_group 0` 足够。

两级存储分别用于当前 Tile 和下一 Tile：当前 Tile 已就绪，下一 Tile 可在计算期间预取。循环末尾的 CTA 汇合同时完成生产者与消费者的阶段交接。

生成的 PTX/SASS 顺序为“下一 Tile 拷贝/提交 → 当前 Tile FMA → 完成等待”。CUDA 12.4.131 Release / `sm_86` 下，双缓冲每线程使用 56 个 Register、每个 block 使用 16 KiB Shared Memory，Stack 和 Spill 均为 0 B；单缓冲对应 61 个 Register、8 KiB Shared Memory。具体指令位置见 [NOTES_PTX](NOTES_PTX.md)。

## 正确性验证和运行方式

现有可执行程序会检查单缓冲和双缓冲两个版本：

```sh
./build/sgemm_ampere --small-only  # 小规模使用 double 累加的独立 CPU reference
./build/sgemm_ampere               # 增加 4096^3 与 pedantic cuBLAS 的对照
./build/sgemm_ampere --benchmark   # 大矩阵上也验证 v5，再比较 v5、单缓冲和双缓冲
```

小规模 CPU reference 读取紧凑的逻辑矩阵，与 GPU 的物理补齐布局分开；输入 padding 填入有限哨兵值，用于发现误读。常量输入的解析结果为 `C=K`。启动前将 C 写成 NaN，比较时只检查逻辑元素的有限性和误差，跳过 padding。漏写、NaN/Inf 或超过 `atol=rtol=1e-2` 的误差都会使程序以非零状态退出。

两个版本都通过了 `K=16,32,48,64,128`，即一、二、三、四、八个 Tile 的独立 CPU 对照，覆盖缓冲区切换、复用、补齐行跨度和常量输入，最大小规模绝对误差为 6.67572021e-6。4096^3 使用同一个 pedantic cuBLAS reference，两个版本的最大绝对误差均为 3.96728516e-4，容差未变。

大矩阵验证的是与 cuBLAS 的结果一致性。Memcheck 和 Racecheck 覆盖两个版本的小规模、多 Tile 测试，分别记录为零错误/零泄漏、零 hazard；4096^3 未运行 Sanitizer。

## 计时方式和两次对照

三个实现使用相同的大矩阵输入与行跨度。准备阶段先运行 50 次 v5，完成同步后等待一秒；之后每个实现预热 20 次，再测五个 batch，每个 batch 提交 200 次操作，使用默认 stream 的 CUDA Event 计时。当前顺序为 v5、单缓冲、双缓冲。

Host/Device 传输和正确性校验放在计时区间外，区间内包含 Kernel 的 Global-to-Shared 拷贝及提交检查。主机检查可能影响提交节奏，Event 间隔也可能包含 GPU 等待提交的空隙。每个 sample 是一个 batch 的平均延迟，保留全部原始值，以 median 为主要结果，总体标准差描述五个 batch 均值的波动。

### 单缓冲初次对照

下面是加入双缓冲之前的一次 Release / `sm_86` 记录，设备为 RTX 3060 Laptop，CUDA 12.4.131，驱动 621.01：

```text
v5     samples_ms=[21.781406250,21.835100098,21.865363770,21.884389648,21.955214844]
ampere samples_ms=[27.168645020,27.246540527,27.277888184,27.402937012,27.466489258]
```

median 分别为 21.865364 ms 和 27.277888 ms，ampere/v5 吞吐比为 0.801578。单缓冲这次更慢，进程运行前后 GPU 温度从 46.6 变为 74.3 C。

当时两个大矩阵输出均通过 pedantic cuBLAS 对照，最大绝对误差为 3.96728516e-4，容差违规数量为零。小规模 aligned / padded 测试的最大误差分别为 4.76837158e-7 / 1.90734863e-6，常量测试精确一致；Memcheck 和 Racecheck 覆盖这些小规模输入，记录为零错误、零 hazard。

### 加入双缓冲后的对照

开启 `--benchmark` 后，先验证三个大矩阵输出，再按上述条件计时，一次记录如下：

```text
v5     samples_ms=[21.703874512,21.748352051,21.758376465,21.799909668,21.846921387]
single samples_ms=[27.031352539,27.108198242,27.181091309,27.237846680,27.323227539]
double samples_ms=[27.763459473,27.880346680,27.964660645,28.005310059,28.062429199]
```

median 分别为 21.758376、27.181091、27.964661 ms，Double/single 吞吐比为 0.971980x，double/v5 为 0.778067x。双缓冲在这次观测中更慢，进程运行前后温度从 44.6 变为 77.1 C。

这是两次固定顺序的运行记录，期间 GPU 状态有变化。稳定性能排名和变慢原因还没有结论。
