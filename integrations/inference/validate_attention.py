"""Run with python -m integrations.inference.validate_attention --device cpu|cuda."""
import argparse
import math
import sys
from dataclasses import replace
from itertools import combinations
from unittest import TestCase, TextTestRunner, defaultTestLoader

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .attention import SelfAttention
from .backends import NativeAttention, ReferenceAttention, SDPAAttention
from .config import ModelConfig
from .validate_primitives import ATOL, RTOL, SEED, cpu64, rotate_reference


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


class LayoutTrace(TorchDispatchMode):
    """Observe the real split and native dispatcher inputs in the layout test only."""

    def __init__(self):
        super().__init__()
        self.native = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.split.Tensor and len(out) == 3:
            self.fused, self.chunks = args[0], out
        if func._schema.name == "cudaoperator::flash_attention":
            self.native = args[:3]
        return out


def storage(x):
    return x.untyped_storage().data_ptr()


class AttentionTests(TestCase):
    device = torch.device("cpu")

    def setUp(self):
        torch.manual_seed(SEED)
        self.cfg = ModelConfig()
        self.backends = [ReferenceAttention(), SDPAAttention()]
        if self.device.type == "cuda":
            self.backends.append(NativeAttention())
        self.model = SelfAttention(self.cfg, self.backends[0]).to(self.device).eval()

    def close(self, actual, expected):
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual.device, self.device)
        a, b = cpu64(actual), cpu64(expected)
        self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())
        torch.testing.assert_close(a, b, rtol=RTOL, atol=ATOL)
        return (a - b).abs().max().item()

    def test_end_to_end(self):
        self.assertIsNone(self.model.qkv.bias)
        self.assertIsNone(self.model.out_proj.bias)
        self.assertFalse(any(p.requires_grad for p in self.model.parameters()))
        for b, n in ((1, 1), (1, 16), (2, 17), (1, 32), (2, 33)):
            x = torch.randn(b, n, self.cfg.hidden_size, device=self.device)
            ids = torch.arange(n, device=self.device) + 5
            if b == 2:
                ids = torch.stack((ids, ids + 93))
            parts = reference_parts(self.model, x, ids)
            for causal in (False, True):
                ref = reference_output(self.model, *parts, causal)
                ys = {}
                for backend in self.backends:
                    name = type(backend).__name__
                    with self.subTest(b=b, n=n, causal=causal, backend=name):
                        self.model.backend = backend
                        y = self.model(x, ids, causal=causal)
                        error = self.close(y, ref)
                        ys[name] = y
                        print(f"B={b} N={n} causal={causal} {name} max_abs={error:.6g}")
                for left, right in combinations(ys, 2):
                    error = self.close(ys[left], ys[right])
                    print(f"pair {left}/{right} max_abs={error:.6g}")

    def test_uniform_core(self):
        # Equal logits imply an exact prefix mean or full mean for V[j] = j.
        q = torch.zeros(2, 4, 33, 64, device=self.device)
        v = torch.arange(33, device=self.device, dtype=q.dtype)[None, None, :, None].expand_as(q)
        for backend in self.backends:
            for causal in (False, True):
                expected = v / 2 if causal else torch.full_like(q, 16)
                self.close(backend(q, q, v, causal=causal), expected)
        for backend in (ReferenceAttention(), SDPAAttention()):
            small = q[..., :8]
            self.close(backend(small, small, v[..., :8], causal=True), v[..., :8] / 2)

    def test_prefix_invariance(self):
        x = torch.randn(2, 33, 256, device=self.device)
        ids = torch.arange(33, device=self.device) + 31
        changed = x.clone()
        changed[:, 17:] += 2
        for backend in self.backends:
            self.model.backend = backend
            for causal in (True, False):
                y = self.model(x, ids, causal=causal)
                z = self.model(changed, ids, causal=causal)
                delta = (y - z).abs()
                self.assertGreater(delta[:, 17:].max().item(), 0.01)
                if causal:
                    self.close(y[:, :17], z[:, :17])
                else:
                    self.assertGreater(delta[:, :17].max().item(), 0.01)
                print(type(backend).__name__, causal, "prefix delta", delta[:, :17].max().item())

    def test_layout(self):
        b, n, h, d = 2, 17, 4, 64
        c = h * d
        # Distinct batch, token, head and feature indices. Exact binary scaling.
        x = torch.arange(b * n * c, device=self.device, dtype=torch.float32).view(b, n, c) / 16384
        ids = torch.arange(n, device=self.device)
        eye = torch.eye(c, device=self.device)
        self.model.qkv.weight.copy_(torch.cat((eye, 2 * eye, 3 * eye)))
        self.model.out_proj.weight.copy_(eye)
        for backend in self.backends:
            self.model.backend = backend
            tensors = {}

            def before_rope(module, args):
                tensors.update(q=args[0], k=args[1])

            def core(module, args, out):
                tensors.update(rq=args[0], rk=args[1], v=args[2], attended=out)

            def before_output(module, args):
                tensors["merged"] = args[0]

            with self.model.rope.register_forward_pre_hook(before_rope), \
                    backend.register_forward_hook(core), \
                    self.model.out_proj.register_forward_pre_hook(before_output), LayoutTrace() as trace:
                y = self.model(x, ids)
            parent = trace.fused
            self.assertEqual(parent.shape, (b, n, 3 * c))
            tensors["fused"] = parent
            for i, name in enumerate(("q", "k", "v")):
                chunk, heads = trace.chunks[i], tensors[name]
                tensors["chunk_" + name] = chunk
                for view in (chunk, heads):
                    self.assertEqual(storage(view), storage(parent))
                    self.assertEqual(view.storage_offset(), i * c)
                self.assertEqual(chunk.stride(), (n * 3 * c, 3 * c, 1))
                self.assertEqual(heads.stride(), (n * 3 * c, d, 3 * c, 1))
                for j in range(h):
                    self.close(heads[:, j], x[..., j * d:(j + 1) * d] * (i + 1))
            for name in ("rq", "rk"):
                self.assertNotEqual(storage(tensors[name]), storage(parent))
            if isinstance(backend, NativeAttention):
                self.assertIsNotNone(trace.native)
                for name, packed in zip(("rq", "rk", "v"), trace.native):
                    source = tensors[name]
                    self.assertTrue(packed.is_contiguous())
                    self.assertEqual(storage(packed) == storage(source), source.is_contiguous())
                    self.close(packed, source)
                    tensors["native_" + name] = packed
            else:
                self.assertIsNone(trace.native)
            a = tensors["attended"]
            tensors["bthd"] = a.transpose(1, 2)
            for j in range(h):
                self.close(tensors["merged"][..., j * d:(j + 1) * d], a[:, j])
            self.close(y, tensors["merged"])
            print(type(backend).__name__, "layout")
            groups = {}
            for name, t in tensors.items():
                owner = groups.setdefault(storage(t), len(groups))
                print(name, tuple(t.shape), t.stride(), t.storage_offset(), "storage", owner)

    def test_invalid(self):
        with self.assertRaisesRegex(ValueError, "MHA"):
            SelfAttention(replace(self.cfg, num_kv_heads=2), ReferenceAttention())
        ids = torch.arange(3, device=self.device)
        x = torch.zeros(2, 3, 256, device=self.device)
        for bad in (x[0], x[..., :-1], x[:, :0], x.half(), x.clone().requires_grad_()):
            with self.assertRaises((ValueError, TypeError)):
                self.model(bad, ids)
        q = torch.zeros(2, 4, 3, 64, device=self.device)
        for backend in self.backends:
            for bad in (q[0], q[:, :2], q[:, :, :2], q.double(), q.clone().requires_grad_()):
                with self.assertRaises((ValueError, TypeError)):
                    backend(q, bad, q, causal=True)
            with self.assertRaises(TypeError):
                backend(q, q, q, causal=1)
            with self.assertRaises(ValueError):
                backend(q, q, q.to("meta"), causal=False)
        cpu = q.cpu()
        with self.assertRaisesRegex(ValueError, "CUDA"):
            NativeAttention()(cpu, cpu, cpu, causal=False)
        if self.device.type == "cuda":
            small = q[..., :32]
            with self.assertRaisesRegex(ValueError, "head_dim"):
                NativeAttention()(small, small, small, causal=True)
            with self.assertRaises(ValueError):
                self.model(x.cpu(), ids.cpu())

    def test_device_path(self):
        if self.device.type == "cpu":
            self.assertNotIn("integrations.pytorch.load_extension", sys.modules)
            self.assertFalse(hasattr(torch.ops.cudaoperator, "flash_attention"))
            return
        self.model.backend = NativeAttention()
        current = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            x = torch.randn(2, 33, 256, device=self.device)
            ids = torch.arange(33, device=self.device) + 17
            outputs = [self.model(x, ids, causal=c) * 2 + 1 for c in (False, True)]
        stream.synchronize()
        parts = reference_parts(self.model, x, ids)
        for causal, y in zip((False, True), outputs):
            err = self.close(y, reference_output(self.model, *parts, causal) * 2 + 1)
            print("side stream", stream.cuda_stream, causal, "max_abs", err)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    AttentionTests.device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.__version__, AttentionTests.device, "seed", SEED, "atol", ATOL, "rtol", RTOL)
    with torch.no_grad(), torch.autocast(args.device, enabled=False):
        suite = defaultTestLoader.loadTestsFromTestCase(AttentionTests)
        result = TextTestRunner(verbosity=2).run(suite)
    if args.device == "cpu":
        assert "integrations.pytorch.load_extension" not in sys.modules
        assert not hasattr(torch.ops.cudaoperator, "flash_attention")
        print("CPU completed without importing loader or registering native op")
    raise SystemExit(0 if result.wasSuccessful() else 1)
