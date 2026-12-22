import os
from functools import cache
from pathlib import Path

from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parents[2]
INTEGRATION = ROOT / "integrations" / "pytorch"
BUILD = Path(os.environ.get("CUDAOPERATOR_BUILD_DIR", ROOT / "out" / "integrations" / "pytorch")).resolve()


@cache
def load_extension():
    BUILD.mkdir(parents=True, exist_ok=True)

    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"
    os.environ["MAX_JOBS"] = "2"

    return load(
        name="cudaoperator_flash_attention",
        sources=[
            str(INTEGRATION / "csrc" / "binding.cpp"),
            str(INTEGRATION / "csrc" / "flash_attention_adapter.cpp"),
            str(INTEGRATION / "csrc" / "registration.cpp"),
            str(INTEGRATION / "csrc" / "cached_attention_adapter.cpp"),
            str(ROOT / "flash_attention" / "flash_attention_v1.cu"),
            str(ROOT / "flash_attention" / "flash_attention_v2.cu"),
            str(ROOT / "flash_attention" / "flash_attention_cached.cu"),
            str(ROOT / "flash_attention" / "flash_attention_decode.cu"),
            str(ROOT / "flash_attention" / "flash_attention_splitkv.cu"),
        ],
        extra_include_paths=[
            str(ROOT / "flash_attention"),
            str(ROOT / "include"),
        ],
        extra_cflags=["-O2"],
        extra_cuda_cflags=["-O2"],
        build_directory=str(BUILD),
        with_cuda=True,
        verbose=True,
    )
