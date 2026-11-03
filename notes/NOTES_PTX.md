# PTX / SASS 学习记录

从 `sgemm_ampere` 的编译结果看 `float4`、Register Tiling 和 Double Buffer 如何生成指令，再对照源码里的访存和同步位置。

## 查看编译结果

使用仓库现有的 Release / `sm_86` 配置：

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target sgemm_ampere --parallel 2
cuobjdump --dump-ptx build/sgemm/CMakeFiles/sgemm_ampere.dir/sgemm_ampere.cu.o
cuobjdump --dump-sass build/sgemm/CMakeFiles/sgemm_ampere.dir/sgemm_ampere.cu.o
cuobjdump --dump-resource-usage build/sgemm/CMakeFiles/sgemm_ampere.dir/sgemm_ampere.cu.o
```

PTX 是虚拟指令集，使用虚拟寄存器；SASS 是面向具体 GPU 架构的机器指令。实际每线程的硬件 Register 用量看 ptxas 报告和目标二进制。

## 单缓冲：从异步拷贝到 FMA

CUDA 12.4.131 在单缓冲的 K Tile 循环中生成了下面这段 PTX，省略了地址计算：

```ptx
cp.async.ca.shared.global [%r5], [%rd36], 16;
cp.async.ca.shared.global [%r6], [%rd19], 16;
cp.async.commit_group;
cp.async.wait_group 0;
bar.sync 0;
```

对应的 `sm_86` SASS 中有两条 `LDGSTS.E.128`，随后是 `LDGDEPBAR`、`DEPBAR.LE SB0, 0x0` 和 `BAR.SYNC.DEFER_BLOCKING`。Tile 由这条异步路径填充，完成等待后由 `LDS.128` 读出，送入 `FFMA` 参与矩阵乘法。

单缓冲 Kernel 的 prologue 中还有三条 `@!PT LDS RZ, [RZ]`，谓词恒假。有效 Tile 的读取位于完成等待之后。

常规搬运路径是 `LDG → Register → STS`；`cp.async` 省去了数据载荷经过普通寄存器再写入 Shared Memory 的中转。地址计算所需的寄存器和计算时的 Shared Memory 读取仍然保留。

`float4` 表达式最终对应哪些访存指令，要看 SASS。`.128` 表示单条指令的传输宽度，warp 级内存事务数量还要结合线程访问地址分析。

## Register、Local Memory 与依赖关系

使用相同 Release 选项时，单缓冲与现有 v5 的 ptxas 结果为：

| Kernel | Register / 线程 | 静态 Shared Memory / block | Stack / 线程 | Spill stores/loads |
|---|---:|---:|---:|---:|
| ampere（单缓冲） | 61 | 8192 B | 0 B | 0/0 B |
| v5 | 123 | 16384 B | 0 B | 0/0 B |

比较资源时，还要考虑 Tile 和 stage 的差别：v5 每线程有 64 个累加器、两级 Shared Memory；单缓冲例子是 16 个累加器、一级存储。

Local Memory 归线程私有，Shared Memory 由 block 内线程共享。动态索引的私有数组、寄存器溢出（Spill）等都可能用到 Local Memory，可结合 PTX 的 `.local`、源码和 ptxas 的 Stack / Spill 报告判断原因。`LDL` / `STL` 访问 Local 地址空间，实际 DRAM 流量还取决于缓存命中情况，相关说明见 [CUDA Programming Guide：Local Memory](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-c-programming-guide/index.html#local-memory)。

`FFMA` 的累加输入依赖此前的部分和，同一个累加器存在数据依赖链；多个独立累加器为指令级并行（Instruction-Level Parallelism，ILP）提供了空间。静态指令数量与动态执行次数是不同的指标。

## 双缓冲：拷贝发起在前，完成等待在后

`sgemm_ampere_double_buffer_kernel` 保留了原来的 Tile 和线程映射，改为两级存储。预加载阶段有两条 `LDGSTS.E.128`，以及对应的提交、完成等待和 CTA Barrier。

在流水线循环中，下一 Tile 的 `LDGSTS.E.128` 位于 0x5d0/0x5e0，`LDGDEPBAR` 在 0x5f0；之后是当前 Tile 的 `LDS.128` / `FFMA`，第一条 FMA 位于 0x650。`DEPBAR.LE SB0, 0x0` 位于 FMA 之后的 0x1830，紧接着是 0x1840 的 CTA Barrier。PTX 同样保留了“拷贝/提交 → 计算 → 完成等待”的顺序。预取条件为 `start+16<K`，最后一块不再提交下一组拷贝。

双缓冲的 ptxas 结果为每线程 56 个 Register、每个 block 16384 B Shared Memory，Stack 和 Spill 均为 0 B。

此前对照中，单缓冲指令编码保持一致，仍为 61 个 Register、8192 B Shared Memory；`cuobjdump` 只调整了文本对齐空格。上述指令地址和资源数量对应记录时的 CUDA 12.4.131 Release / `sm_86` 构建。

异步拷贝、group 和完成等待的语义见 [PTX ISA 8.4](https://docs.nvidia.com/cuda/archive/12.4.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async)。这里的静态顺序展示了流水线结构，实际拷贝/计算重叠量仍未测量；ILP 利用、延迟隐藏、实际 occupancy 和瓶颈要结合运行时数据分析。
