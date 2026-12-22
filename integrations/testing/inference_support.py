"""Fixed model fixtures, inference checks and full-history greedy reference."""
from unittest import TestCase

import torch

from ..inference.config import ModelConfig
from .numerical import ATOL, RTOL, cpu64

CFG = ModelConfig()
DEVICE = torch.device("cuda:0")
SIZE = 8448
reject = TestCase().assertRaises


def metrics(actual, reference):
    assert actual.device == DEVICE and actual.dtype == torch.float32 and not actual.requires_grad
    x, y = cpu64(actual), cpu64(reference)
    assert x.shape == y.shape and torch.isfinite(y).all()
    delta = (x - y).abs()
    result = dict(max_abs=delta.max().item(), mean_abs=delta.mean().item(),
                  violations=int((delta > ATOL + RTOL * y.abs()).sum()),
                  nan=int(x.isnan().sum()), inf=int(x.isinf().sum()))
    assert not (result["violations"] or result["nan"] or result["inf"]), result
    return result


def tokens(n):
    return ((torch.arange(n, device=DEVICE) * 71 + 13) % CFG.vocab_size)[None]


def greedy_reference(model, prompt, budget):
    """Use the complete prefix on every step, with no request or KV state."""
    p = prompt.size(1)
    history = prompt.new_empty(1, p + budget)
    history[:, :p] = prompt
    scores = []
    for end in range(p, p + budget):
        logits = model(history[:, :end], last_token_only=True)
        history[:, end] = logits[:, 0].argmax(dim=-1)
        scores.append(cpu64(logits))
    return tuple(history[0, p:].tolist()), scores
