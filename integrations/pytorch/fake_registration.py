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
