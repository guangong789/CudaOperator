"""Matched frozen models for inference measurements."""
import torch

from ..inference.backends import NativeCachedAttention, SDPAAttention
from ..inference.engine import InferenceEngine
from ..inference.model import DecoderModel
from .inference_support import CFG, DEVICE


def engines():
    sdpa = DecoderModel(CFG, SDPAAttention()).to(DEVICE).eval()
    paths = {"sdpa": InferenceEngine(sdpa)}
    for name, algo, splits in (("c1", "c1_v2", None), ("s32", "split_kv", 32)):
        backend = NativeCachedAttention(decode_algorithm=algo, num_splits=splits)
        model = DecoderModel(CFG, backend).to(DEVICE).eval()
        model.load_state_dict(sdpa.state_dict())
        for a, b in zip(model.buffers(), sdpa.buffers(), strict=True):
            assert torch.equal(a, b)  # RoPE buffers are non-persistent.
        paths[name] = InferenceEngine(model)
    return paths
