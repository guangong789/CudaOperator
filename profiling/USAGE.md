# Flash Attention CLI Profiling

Run from the repository root on WSL/Linux with CUDA, CMake, Nsight Compute CLI, and Python 3.9+. Set `CMAKE_CUDA_ARCHITECTURES` when building for a GPU other than the default CC 8.6.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target bm_flash_attention
./build/bm_flash_attention --benchmark --version v2 --mode causal

run=$(python3 scripts/profile_ncu.py capture \
  --version v2 --mode causal \
  --batch 1 --heads 2 --seq-len 67 --head-dim 64 --warmup 1)

python3 scripts/profile_ncu.py extract "$run/capture.ncu-rep"
```

Use `--mode non_causal` for a separate capture. Omit the shape flags for the benchmark defaults (`B=4 H=8 N=1024 D=64`, FP32, seed `2026`). NCU skips the specified warmup launches and captures one target launch. Warmup defaults to zero.

V2 specializes D64. Other supported head dimensions fall back to V1, and the manifest records the kernel that ran as `effective_version`.

Each capture writes `manifest.json`, `capture.ncu-rep`, `capture.log`, `raw.csv`, and `result.json` under `out/profiling/flash_attention/<version>/`. The manifest records the workload, environment, command, and file hashes. Results retain raw metric names, values, and units alongside normalized values. Missing optional metrics are `null` with a reason.

`extract` writes fresh CSV and JSON files in a separate directory without running the kernel. It verifies the report hash against the sibling manifest or one passed with `--manifest`. For a standalone report, the original workload is marked unknown.

Verified on an RTX 3060 Laptop GPU (CC 8.6) with NCU 2024.1.1. The Core preset uses kernel replay, cache flushing, and the GPU's existing clocks.

在 WSL/Linux 的仓库根目录执行，需要 CUDA、CMake、Nsight Compute CLI 和 Python 3.9+。默认编译架构为 CC 8.6，使用其他 GPU 时请设置 `CMAKE_CUDA_ARCHITECTURES`。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target bm_flash_attention
./build/bm_flash_attention --benchmark --version v2 --mode causal

run=$(python3 scripts/profile_ncu.py capture \
  --version v2 --mode causal \
  --batch 1 --heads 2 --seq-len 67 --head-dim 64 --warmup 1)

python3 scripts/profile_ncu.py extract "$run/capture.ncu-rep"
```

用 `--mode non_causal` 单独采集非因果模式。省略形状参数时沿用 benchmark 默认配置（`B=4 H=8 N=1024 D=64`、FP32、seed `2026`）。NCU 跳过指定次数的预热，只采集一次目标 launch。预热默认是零次。

V2 专门支持 D64。其他受支持的 head dimension 会回退到 V1，manifest 的 `effective_version` 记录实际运行的 kernel 版本。

每次采集在 `out/profiling/flash_attention/<version>/` 下生成独立目录，保存 `manifest.json`、`capture.ncu-rep`、`capture.log`、`raw.csv` 和 `result.json`。Manifest 记录输入配置、环境、命令和文件哈希。结果同时保留指标的原始名称、数值、单位及规范化数值。缺失的可选指标标为 `null`，并记录原因。

`extract` 在新目录中导出 CSV 和 JSON，无需重新执行 kernel。它会用报告同目录下的 manifest 或 `--manifest` 指定的文件校验报告哈希。只有报告时，原始输入配置标为未知。

已在 RTX 3060 Laptop GPU（CC 8.6）和 NCU 2024.1.1 上验证。Core 预设使用 kernel replay、清空缓存及 GPU 当前时钟设置。

### Tests / 测试

```bash
./flash_attention/test_flash_attention.sh --version v2
python3 -m unittest discover -s profiling/tests -v
```
