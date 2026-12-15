import os
from functools import cache
from pathlib import Path

from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parents[2]
INTEGRATION = ROOT / "integrations" / "pytorch"
BUILD = ROOT / "out" / "integrations" / "pytorch"


@cache
def load_extension():
    BUILD.mkdir(parents=True, exist_ok=True)

    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"
    os.environ["MAX_JOBS"] = "2"

    return load(
        name="cudaoperator_flash_attention",
        sources=[
            str(INTEGRATION / "binding.cpp"),
            str(INTEGRATION / "flash_attention_adapter.cpp"),
            str(INTEGRATION / "registration.cpp"),
            str(ROOT / "flash_attention" / "flash_attention_v1.cu"),
            str(ROOT / "flash_attention" / "flash_attention_v2.cu"),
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
