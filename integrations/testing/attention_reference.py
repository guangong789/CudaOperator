"""Independent attention oracles and deterministic square operator fixtures."""
import math

import torch

from .numerical import cpu64

QUERY_CHUNK = 128


def reference_parts(model, x, ids):
    """Three CPU FP64 projections and indexed head slices, independent of the fused path."""
    cfg = model.config
    c, d = cfg.hidden_size, cfg.head_dim
    x = cpu64(x)
    weight = cpu64(model.qkv.weight)
    parts = []
    for start in (0, c, 2 * c):
        projected = x @ weight[start:start + c].T
        heads = [projected[..., j:j + d] for j in range(0, c, d)]
        parts.append(torch.stack(heads, dim=1))
    q, k, v = parts
    return (rotate_reference(q, ids, cfg.rope_theta),
            rotate_reference(k, ids, cfg.rope_theta), v)


def reference_output(model, q, k, v, causal):
    # Each row only constructs logits for visible keys. No production mask or head merge.
    b, h, n, d = q.shape
    joined = q.new_empty(b, n, h * d)
    for i in range(n):
        end = i + 1 if causal else n
        scores = (q[:, :, i:i + 1] * k[:, :, :end]).sum(-1) / math.sqrt(d)
        weights = (scores - scores.amax(-1, keepdim=True)).exp()
        weights /= weights.sum(-1, keepdim=True)
        row = (weights.unsqueeze(-1) * v[:, :, :end]).sum(-2)
        for head in range(h):
            joined[:, i, head * d:(head + 1) * d] = row[:, head]
    return joined @ cpu64(model.out_proj.weight).T


def rotate_reference(x, positions, theta):
    """Independent scalar angles and indexed pairs, also supporting signed offsets."""
    x = cpu64(x)
    b, _, n, d = x.shape
    out = torch.empty_like(x)
    for batch, ids in enumerate(positions.cpu().expand(b, n).tolist()):
        for row, pos in enumerate(ids):
            for i in range(d // 2):
                angle = pos / theta ** (2 * i / d)
                c, s = math.cos(angle), math.sin(angle)
                j = i + d // 2
                a, z = x[batch, :, row, i], x[batch, :, row, j]
                out[batch, :, row, i] = a * c - z * s
                out[batch, :, row, j] = z * c + a * s
    return out


def make_inputs(shape, mode, seed):
    b, h, n, d = shape
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def sample():
        size = (b + 1, h, n, d) if mode == "offset" else shape
        x = torch.randn(size, device="cuda", dtype=torch.float32, generator=generator)
        return x[1:] if mode == "offset" else x

    q, k, v = sample(), sample(), sample()
    if mode == "zeros":
        q.zero_()
        k.zero_()
        v.zero_()
    elif mode == "constant":
        q.fill_(0.5)
        k.fill_(-0.25)
        v.fill_(1.25)
    elif mode == "small":
        for x in (q, k, v):
            x.mul_(1e-3)
    elif mode == "mixed_scale":
        q.mul_(1e2)
        k.mul_(1e-2)
        v.mul_(10)
    elif mode == "amplified":
        q.mul_(3)
        k.mul_(3)
    elif mode == "high_scores":
        # Each scaled dot product is in [1000, 1007], far from FP32 overflow.
        q.zero_()[..., 0] = 8
        k.zero_()[..., 0] = 1000 + torch.arange(n, device=q.device) % 8
    elif mode in ("growing_max", "fixed_max"):
        # Q=8*e0 cancels 1/sqrt(64). The final causal query sees 32+32+3 keys.
        # V=e_tile exposes each tile's remaining probability mass separately.
        q.zero_()[..., 0] = 8
        k.zero_()
        v.zero_()
        scores = (0, 4, 8) if mode == "growing_max" else (4, 4, 4)
        for tile, score in enumerate(scores):
            rows = slice(32 * tile, 32 * (tile + 1))
            k[..., rows, 0] = score
            v[..., rows, tile] = 1
    elif mode == "constant_v":
        v = v[..., :1, :].expand_as(v).contiguous()
    elif mode in ("zero_q", "zero_k", "zero_v"):
        {"zero_q": q, "zero_k": k, "zero_v": v}[mode].zero_()
    elif mode not in ("random", "offset"):
        raise ValueError(mode)
    return q, k, v


def reference_attention(q, k, v, causal, dtype):
    # On this wheel CUDA FP64 softmax produced non-unit row sums at N=513.
    # Keep the high-precision reference independent of the CUDA backend.
    device = "cpu" if dtype == torch.float64 else q.device
    q, k, v = (x.to(device=device, dtype=dtype) for x in (q, k, v))
    n, d = q.shape[-2:]
    positions = torch.arange(n, device=q.device)
    result = torch.empty_like(q)
    # Chunk only GPU queries. Every softmax spans the full key dimension.
    chunk = QUERY_CHUNK if q.is_cuda else n
    for start in range(0, n, chunk):
        rows = slice(start, start + chunk)
        scores = (q[..., rows, :] @ k.transpose(-2, -1)) / math.sqrt(d)
        if not torch.isfinite(scores).all().item():
            raise ValueError("Non-finite reference score before masking")
        if causal:
            scores.masked_fill_(positions[None, :] > positions[rows, None], -math.inf)
        probabilities = torch.softmax(scores, dim=-1)
        row_error = (probabilities.sum(dim=-1) - 1).abs().max().item()
        if not math.isfinite(row_error) or row_error > 16 * torch.finfo(dtype).eps:
            raise ValueError(f"Invalid {dtype} softmax at query block {start}, row error {row_error}")
        result[..., rows, :] = probabilities @ v
    return result
