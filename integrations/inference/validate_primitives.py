"""Run from the repository root with python -m integrations.inference.validate_primitives."""
import argparse
import math
from dataclasses import FrozenInstanceError, replace
from unittest import TestCase, TextTestRunner, defaultTestLoader

import torch
from torch import nn

from .config import ModelConfig
from .primitives import RMSNorm, RotaryEmbedding, SwiGLU, TokenIO

SEED = 2026
ATOL, RTOL = 1e-5, 1e-4


def cpu64(x):
    return x.to(device="cpu", dtype=torch.float64)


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


class PrimitiveTests(TestCase):
    device = torch.device("cpu")

    def setUp(self):
        torch.manual_seed(SEED)
        self.cfg = ModelConfig()

    def close(self, actual, expected, label):
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual.device, self.device)
        a, b = cpu64(actual), cpu64(expected)
        self.assertEqual(a.shape, b.shape)
        self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())
        print(f"{label} max_abs={(a - b).abs().max().item():.6g}")
        torch.testing.assert_close(a, b, atol=ATOL, rtol=RTOL)

    def test_config(self):
        cfg = self.cfg
        with self.assertRaises(FrozenInstanceError):
            cfg.hidden_size = 512
        self.assertEqual((cfg.vocab_size, cfg.hidden_size, cfg.num_layers, cfg.num_heads,
                          cfg.num_kv_heads, cfg.head_dim, cfg.intermediate_size,
                          cfg.max_position_embeddings, cfg.rope_theta, cfg.rms_norm_eps,
                          cfg.tie_word_embeddings, cfg.dtype, cfg.linear_bias, cfg.dropout),
                         (4096, 256, 4, 4, 4, 64, 768, 2048, 10000, 1e-5,
                          True, torch.float32, False, 0.0))
        self.assertEqual(replace(cfg, num_kv_heads=2).num_kv_heads, 2)
        for change in (dict(vocab_size=0), dict(num_heads=0), dict(num_layers=-1),
                       dict(num_kv_heads=3), dict(num_kv_heads=0), dict(hidden_size=255),
                       dict(head_dim=63, hidden_size=252), dict(max_position_embeddings=0),
                       dict(intermediate_size=True), dict(rope_theta=math.inf),
                       dict(rope_theta=0), dict(rms_norm_eps=-1), dict(rms_norm_eps=math.nan),
                       dict(tie_word_embeddings=1), dict(dtype=torch.float16)):
            with self.subTest(change=change), self.assertRaises((ValueError, TypeError)):
                replace(cfg, **change)

    def test_rmsnorm(self):
        c = self.cfg.hidden_size
        norm = RMSNorm(self.cfg).to(self.device)
        self.assertEqual(list(dict(norm.named_parameters())), ["weight"])
        norm.weight.copy_(torch.linspace(-1.0, 2.0, c))
        x = torch.randn(2, 5, c, device=self.device) + 2
        x[0, 0].zero_()
        x[0, 1].fill_(3)
        x[1, 2].mul_(1e-5)
        ref = cpu64(x)
        for row in ref.view(-1, c):
            rms = math.sqrt(math.fsum(t * t for t in row.tolist()) / c + self.cfg.rms_norm_eps)
            row.div_(rms)
        y = norm(x)
        self.close(y, ref * cpu64(norm.weight), "RMSNorm")
        self.assertEqual(y[0, 0].count_nonzero(), 0)
        x[1, 4].zero_()
        self.assertTrue(torch.equal(norm(x).flatten(0, 1)[:-1], y.flatten(0, 1)[:-1]))
        with self.assertRaises(ValueError):
            norm(x[..., :-1])
        with self.assertRaises(TypeError):
            norm(x.double())

    def test_rotary(self):
        for b, h, hk, n, d, theta in [(1, 1, 1, 1, 8, 10000), (2, 4, 4, 17, 64, 10000),
                                       (2, 9, 3, 5, 64, 100000)]:
            cfg = replace(self.cfg, num_heads=h, num_kv_heads=hk, head_dim=d,
                          hidden_size=h * d, rope_theta=theta)
            rope = RotaryEmbedding(cfg).to(self.device)
            q = torch.randn(b, n, h, d, device=self.device).transpose(1, 2)
            k = torch.randn(b, hk, n, d, device=self.device)
            ids = torch.arange(n, device=self.device, dtype=torch.int32)
            if b > 1:
                ids = torch.stack((ids, ids + 2048 - n)).long()
            rq, rk = rope(q, k, ids)
            for x, y, name in [(q, rq, "Q"), (k, rk, "K")]:
                self.close(y, rotate_reference(x, ids, theta), f"RoPE {name} {tuple(x.shape)}")
                self.assertTrue(torch.equal(y[0, :, 0], x[0, :, 0]))
                self.close(y.norm(dim=-1), cpu64(x).norm(dim=-1), "norm")
        # <R(p)q, R(r)k> = <q, R(r-p)k> for signed differences.
        rope = RotaryEmbedding(self.cfg).to(self.device)
        q, k = torch.randn(2, 2, 4, 5, 64, device=self.device).unbind()
        p = torch.tensor([0, 7, 32, 201, 2047], device=self.device)
        r = p.flip(0)
        rq, _ = rope(q, k, p)
        _, rk = rope(q, k, r)
        rel = rotate_reference(k, r - p, self.cfg.rope_theta)
        self.close((rq * rk).sum(-1), (cpu64(q) * rel).sum(-1), "relative dot")

    def test_rotary_invalid(self):
        rope = RotaryEmbedding(self.cfg).to(self.device)
        q = torch.zeros(2, 4, 3, 64, device=self.device)
        ids = torch.arange(3, device=self.device)
        for pos in (ids - 1, ids + 2046, ids.float(), ids[:2], ids[None], ids[:, None],
                    ids.expand(2, 1, 3)):
            with self.subTest(shape=pos.shape), self.assertRaises((ValueError, TypeError)):
                rope(q, q, pos)
        for bad in (q[0], q[:1], q[:, :2], q[:, :, :2], q[:, :, :0], q[..., :-1], q.double()):
            with self.assertRaises((ValueError, TypeError)):
                rope(q, bad, ids)
        with self.assertRaises(ValueError):
            rope(q[..., :32], q[..., :32], ids)
        if self.device.type == "cuda":
            with self.assertRaises(ValueError):
                rope(q, q, ids.cpu())

    def test_swiglu(self):
        cfg = self.cfg
        c, f = cfg.hidden_size, cfg.intermediate_size
        net = SwiGLU(cfg).to(self.device)
        x = torch.randn(2, 7, c, device=self.device)
        self.assertIsNone(net.gate_up.bias)
        self.assertIsNone(net.down.bias)
        # Retain the actual parent allocation for view checks.
        parents = []
        hook = net.gate_up.register_forward_hook(lambda m, args, out: parents.append(out))
        gate, up = net.project_gate_up(x)
        hook.remove()
        parent, = parents
        self.assertEqual(parent.shape, (2, 7, 2 * f))
        for i, view in enumerate((gate, up)):
            self.assertEqual(view.shape, (2, 7, f))
            self.assertEqual(view.stride(), (7 * 2 * f, 2 * f, 1))
            self.assertFalse(view.is_contiguous())
            self.assertEqual(view.untyped_storage().data_ptr(), parent.untyped_storage().data_ptr())
            self.assertEqual(view.storage_offset(), parent.storage_offset() + i * f)
        print("gate/up", gate.stride(), gate.storage_offset(), up.storage_offset())
        gate_ref = nn.Linear(c, f, bias=False, dtype=torch.float64)
        up_ref = nn.Linear(c, f, bias=False, dtype=torch.float64)
        down_ref = nn.Linear(f, c, bias=False, dtype=torch.float64)
        gate_ref.weight.copy_(net.gate_up.weight[:f])
        up_ref.weight.copy_(net.gate_up.weight[f:])
        down_ref.weight.copy_(net.down.weight)
        g, u = gate_ref(cpu64(x)), up_ref(cpu64(x))
        self.close(gate, g, "gate")
        self.close(up, u, "up")
        self.close(net(x), down_ref(g * torch.sigmoid(g) * u), "SwiGLU")

    def test_token_io(self):
        cfg = self.cfg
        for tied in (True, False):
            io = TokenIO(replace(cfg, tie_word_embeddings=tied))
            initial = io.embedding.weight.clone()

            def check_weights():
                w, head = io.embedding.weight, io.lm_head.weight
                self.assertTrue(torch.equal(w.cpu(), initial))
                self.assertEqual(w is head, tied)
                self.assertEqual(w.data_ptr() == head.data_ptr(), tied)
                self.assertEqual(len(list(io.parameters())), 1 if tied else 2)
                self.assertIsNone(io.lm_head.bias)
                self.assertFalse(any(p.requires_grad for p in io.parameters()))

            check_weights()
            io.to(self.device)
            check_weights()
            io.requires_grad_(False)
            check_weights()
            ids = torch.tensor([[0, 1, 4095], [3, 1, 0]], device=self.device)
            rows = torch.stack([io.embedding.weight[i] for i in ids.flatten().tolist()])
            self.close(io(ids), rows.view(2, 3, -1), f"embedding tied={tied}")
            hidden = torch.randn(2, 3, cfg.hidden_size, device=self.device) * 0.1
            logits = io.project(hidden)
            expected = torch.einsum("bnc,vc->bnv", cpu64(hidden), cpu64(io.lm_head.weight))
            self.close(logits, expected, f"logits tied={tied}")
            self.close(io.project(hidden[:, -1]), logits[:, -1], "last logits")
            io.cpu()
            check_weights()
            self.assertEqual(io.embedding.weight.device.type, "cpu")

    def test_parameter_replacement(self):
        # Exercise _apply even when the default device conversion preserves identity.
        io = TokenIO(replace(self.cfg, vocab_size=32))
        original = io.embedding.weight
        previous = torch.__future__.get_overwrite_module_params_on_conversion()
        try:
            torch.__future__.set_overwrite_module_params_on_conversion(True)
            io.to(self.device)
        finally:
            torch.__future__.set_overwrite_module_params_on_conversion(previous)
        self.assertIsNot(io.embedding.weight, original)
        self.assertIs(io.embedding.weight, io.lm_head.weight)
        self.assertTrue(torch.equal(io.lm_head.weight.cpu(), original))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    PrimitiveTests.device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.__version__, PrimitiveTests.device, "seed", SEED, "atol", ATOL, "rtol", RTOL)
    with torch.no_grad(), torch.autocast(args.device, enabled=False):
        suite = defaultTestLoader.loadTestsFromTestCase(PrimitiveTests)
        result = TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
