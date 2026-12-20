import torch

if __package__:
    from .load_extension import load_extension
else:
    from load_extension import load_extension

INT_MAX = 2**31 - 1


def flash_attention_fake(q, k, v, causal):
    for t in (q, k, v):
        torch._check(t.is_cuda)
        torch._check(t.dtype == torch.float32)
        torch._check(t.ndim == 4)
        torch._check(t.layout == torch.strided)
        torch._check(t.is_contiguous())
        torch._check(not t.requires_grad)
        torch._check(not t.is_neg())
        torch._check(t.device == q.device)

    # Shape consistency
    for t in (k, v):
        for i in range(4):
            torch._check(t.shape[i] == q.shape[i])

    B, H, N, D = q.shape
    torch._check(D == 64)

    # Dimension constraints
    for size in (B, H, N):
        torch._check(size > 0)
        torch._check(size <= INT_MAX)
    torch._check(B * H <= INT_MAX)

    return torch.empty_like(q)


# The schema must exist before registration, including on standalone import.
load_extension()
if not torch._C._dispatch_has_kernel_for_dispatch_key("cudaoperator::flash_attention", "Meta"):
    torch.library.register_fake("cudaoperator::flash_attention")(flash_attention_fake)


def _cached(q, k, v, length, *, prefill=False, workspace=None, splits=None):
    for x in (q, k, v) if workspace is None else (q, k, v, workspace):
        torch._check(x.is_cuda and x.device == q.device)
        torch._check(x.layout == torch.strided and x.dtype == torch.float32)
        torch._check(not x.requires_grad and not x.is_neg())
        torch._check(x.is_contiguous())
    torch._check(q.ndim == k.ndim == v.ndim == 4)
    heads, capacity = q.size(1), k.size(2)
    torch._check(heads > 0)
    torch._check(heads <= (65535 if prefill or workspace is not None else INT_MAX))
    torch._check(length > 0)
    torch._check(length <= capacity)
    torch._check(capacity <= INT_MAX)
    for x in (q, k, v):
        torch._check(x.size(0) == 1)
        torch._check(x.size(1) == heads)
        torch._check(x.size(3) == 64)
    torch._check(v.size(2) == capacity)
    torch._check(q.size(2) == (length if prefill else 1))
    if workspace is not None:
        torch._check(workspace.ndim == 1)
        torch._check(splits >= 2)
        torch._check(splits <= 32)
        torch._check(workspace.numel() >= heads * splits * 66)
    # The adapter allocates canonical contiguous output even for singleton strides.
    return q.new_empty(q.shape)


def cached_prefill_fake(q, k_cache, v_cache, kv_len):
    return _cached(q, k_cache, v_cache, kv_len, prefill=True)


def cached_decode_fake(q, k_cache, v_cache, kv_len):
    return _cached(q, k_cache, v_cache, kv_len)


def split_kv_decode_fake(q, k_cache, v_cache, workspace, kv_len, num_splits):
    return _cached(q, k_cache, v_cache, kv_len, workspace=workspace, splits=num_splits)


for name, impl in (("cached_prefill", cached_prefill_fake),
                   ("cached_decode", cached_decode_fake),
                   ("split_kv_decode", split_kv_decode_fake)):
    op = "cudaoperator::" + name
    if not torch._C._dispatch_has_kernel_for_dispatch_key(op, "Meta"):
        torch.library.register_fake(op)(impl)
