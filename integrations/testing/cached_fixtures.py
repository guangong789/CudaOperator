"""Shared cached attention inputs, independent oracle and workspace guards."""
import torch

from .attention_reference import reference_attention
from .tensor_metadata import storage

NAMES = ("cached_prefill", "cached_decode", "split_kv_decode")
PAD, SENTINEL = 33, -123456.


def inputs(h, t, length, capacity, mode="random"):
    # Layer 1 of a physical [layers,2,1,H,P,D] cache. Both views have offsets.
    cache = torch.empty(2, 2, 1, h, capacity, 64, device="cuda").normal_()
    k, v = cache[1].unbind(0)
    q = torch.randn(2, h, t, 64, device="cuda")[1:]
    if t == 1:
        q = q.as_strided(q.shape, (3*h*64, 64, 3*h*64, 1))
    if mode == "high":
        q.zero_()[..., 0] = 8
        k.zero_()[..., 0] = 1000 + torch.arange(capacity, device=q.device) % 8
    if mode == "uneven":
        q.zero_()
        k.zero_()
        v.zero_()[:, :, 2:length].fill_(10)
    for x in (q, k, v):
        assert x.is_contiguous() and x.storage_offset() > 0
        assert x.data_ptr() == storage(x) + x.storage_offset()*x.element_size()
    assert storage(k) == storage(v) and k.data_ptr() + k.nbytes == v.data_ptr()
    return q, k, v


def reference(q, k, v, length, prefill):
    # The existing FP64 oracle masks only square prefill. Decode sees every valid key.
    return reference_attention(q, k[:, :, :length], v[:, :, :length], prefill, torch.float64)


def check_output(out, q, *others):
    assert out.shape == q.shape and out.dtype == q.dtype and out.device == q.device
    assert out.is_contiguous() and out.storage_offset() == 0 and not out.requires_grad
    assert all(storage(out) != storage(x) for x in (q, *others))


def scratch(h):
    base = torch.full((2*PAD + h*32*66,), SENTINEL, device="cuda")
    return base, base[PAD:-PAD]


def check_scratch(before, after, h, s):
    end = PAD + h*s*66
    assert torch.equal(before[:PAD], after[:PAD]) and torch.equal(before[end:], after[end:])
    assert not torch.equal(before[PAD:end], after[PAD:end])
