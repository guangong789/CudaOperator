"""M07.1 model acceptance. Run as a module with --device cpu or --device cuda."""
import argparse
import sys
from contextlib import ExitStack
from dataclasses import replace
from itertools import combinations
from unittest import TestCase, TextTestRunner, defaultTestLoader

import torch

from ..backends import NativeAttention, ReferenceAttention, SDPAAttention
from ..config import ModelConfig
from ..model import DecoderModel
from ...testing.attention_reference import reference_output, reference_parts
from ...testing.numerical import ATOL, RTOL, SEED, cpu64


def norm64(x, weight, eps):
    denominator = (x.square().sum(-1, keepdim=True) / x.size(-1) + eps).sqrt()
    return (x / denominator) * cpu64(weight)


def layer64(layer, x, positions, eps):
    normalized = norm64(x, layer.norm1.weight, eps)
    q, k, v = reference_parts(layer.attention, normalized, positions)
    u = x + reference_output(layer.attention, q, k, v, causal=True)
    z = norm64(u, layer.norm2.weight, eps)
    f = layer.ffn.down.weight.size(1)
    gate = z @ cpu64(layer.ffn.gate_up.weight[:f]).T
    up = z @ cpu64(layer.ffn.gate_up.weight[f:]).T
    return u + (gate * torch.sigmoid(gate) * up) @ cpu64(layer.ffn.down.weight).T


def logits64(model, ids):
    """Read weights only. No production modules or attention backends are called."""
    ids = ids.cpu().long()
    x = cpu64(model.io.embedding.weight)[ids]
    positions = torch.arange(ids.size(1))
    eps = model.config.rms_norm_eps
    for layer in model.layers:
        x = layer64(layer, x, positions, eps)
    hidden = norm64(x, model.final_norm.weight, eps)
    return hidden @ cpu64(model.io.lm_head.weight).T


class ModelTests(TestCase):
    device = torch.device("cpu")

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(SEED)
        cls.cfg = ModelConfig()
        baseline = DecoderModel(cls.cfg, ReferenceAttention()).eval()
        cls.models = {"reference": baseline}
        for name, backend in (("sdpa", SDPAAttention()), ("native", NativeAttention())):
            if name == "native" and cls.device.type == "cpu":
                continue
            model = DecoderModel(cls.cfg, backend).eval()
            model.load_state_dict(baseline.state_dict(), strict=True)
            cls.models[name] = model
        for model in cls.models.values():
            model.to(cls.device)

    def close(self, actual, expected):
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual.device, self.device)
        self.assertFalse(actual.requires_grad)
        a, b = cpu64(actual), cpu64(expected)
        self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())
        torch.testing.assert_close(a, b, rtol=RTOL, atol=ATOL)
        return (a - b).abs().max().item()

    def ids(self, b, t):
        return (torch.arange(b * t, device=self.device).view(b, t) * 71 + 13) % self.cfg.vocab_size

    def test_backend_loading(self):
        if self.device.type == "cpu":
            with self.assertRaisesRegex(ValueError, "requires CUDA"):
                DecoderModel(self.cfg, NativeAttention())(self.ids(1, 2))
            self.assertNotIn("integrations.pytorch.load_extension", sys.modules)
            return
        from integrations.pytorch.load_extension import load_extension

        model = self.models["native"]
        ids = self.ids(1, 2)
        before = load_extension.cache_info()
        first = model(ids)
        cold = load_extension.cache_info()
        self.close(model(ids), first)
        warm = load_extension.cache_info()
        print("loader", before, cold, warm)
        self.assertEqual(cold.misses - before.misses, int(not before.currsize))
        self.assertEqual(warm.misses, cold.misses)
        self.assertEqual(warm.hits - cold.hits, self.cfg.num_layers)

    def test_boundary_and_recovery(self):
        with self.assertRaisesRegex(ValueError, "MHA"):
            DecoderModel(replace(self.cfg, num_kv_heads=2), ReferenceAttention())
        limit = self.cfg.max_position_embeddings
        ids = torch.tensor([[0, self.cfg.vocab_size - 1]], device=self.device)
        invalid = [
            (ids[0], ValueError), (ids.unsqueeze(0), ValueError),
            (ids[:, :0], ValueError), (ids[:0], ValueError),
            (ids.float(), TypeError), (ids.bool(), TypeError),
            (ids - 1, ValueError), (ids + 1, ValueError),
            (self.ids(1, limit + 1), ValueError),
            (ids.cpu() if ids.is_cuda else ids.to("meta"), ValueError),
        ]
        for name, model in self.models.items():
            with self.subTest(backend=name):
                expected = model(ids)
                for bad, error in invalid:
                    with self.assertRaises(error):
                        model(bad)
                with self.assertRaises(TypeError):
                    model(ids, last_token_only=1)
                self.close(model(ids.int()), expected)

    def test_layer_residuals(self):
        # Distinct non-unit scales catch swapped norms that all-one weights would hide.
        model = DecoderModel(self.cfg, ReferenceAttention()).to(self.device)
        for i, layer in enumerate(model.layers):
            layer.norm1.weight.uniform_(0.5, 0.9)
            layer.norm2.weight.uniform_(1.0, 1.1 + i / 10)
        model.final_norm.weight.uniform_(0.7, 1.2)
        x = torch.randn(2, 7, self.cfg.hidden_size, device=self.device)
        saved = x.clone()
        positions = torch.arange(7, device=self.device)
        layer = model.layers[0]
        y = layer(x, positions)
        self.assertTrue(torch.equal(x, saved))
        self.assertFalse(torch._C._is_alias_of(x, y))
        self.close(y, layer64(layer, cpu64(saved), positions.cpu(), self.cfg.rms_norm_eps))
        ids = self.ids(2, 7)
        self.close(model(ids), logits64(model, ids))

    def test_logits(self):
        for batch, t in ((1, 1), (1, 16), (2, 17), (1, 32), (2, 33)):
            ids = self.ids(batch, t)
            expected = logits64(self.models["reference"], ids)
            outputs = {}
            for name, model in self.models.items():
                with self.subTest(backend=name, batch=batch, length=t):
                    inputs = []

                    def observe(module, args):
                        inputs.append(tuple(args[0].shape))

                    with model.io.lm_head.register_forward_pre_hook(observe):
                        full = model(ids)
                        last = model(ids, last_token_only=True)
                    c, v = self.cfg.hidden_size, self.cfg.vocab_size
                    self.assertEqual(inputs, [(batch, t, c), (batch, 1, c)])
                    self.assertEqual(full.shape, (batch, t, v))
                    self.assertEqual(last.shape, (batch, 1, v))
                    outputs[name] = full
                    full_err = self.close(full, expected)
                    last_err = self.close(last, expected[:, -1:])
                    select_err = self.close(last, full[:, -1:])
                    print(f"B={batch} T={t} {name} full={full_err:.7g} last={last_err:.7g} "
                          f"select={select_err:.7g} head={inputs}")
            for left, right in combinations(outputs, 2):
                err = self.close(outputs[left], outputs[right])
                print(f"{left}/{right} delta={err:.7g}")

    def test_max_position(self):
        t = self.cfg.max_position_embeddings
        ids = self.ids(1, t)
        outputs = {}

        def capture(module, args):
            observed.append(args[2].cpu())

        for name, model in self.models.items():
            observed = []
            with ExitStack() as hooks:
                for layer in model.layers:
                    hooks.enter_context(layer.attention.rope.register_forward_pre_hook(capture))
                outputs[name] = model(ids, last_token_only=True)
            self.assertEqual(len(observed), self.cfg.num_layers)
            for positions in observed:
                self.assertTrue(torch.equal(positions, torch.arange(t)))
            self.assertEqual(outputs[name].shape, (1, 1, self.cfg.vocab_size))
        for left, right in combinations(outputs, 2):
            err = self.close(outputs[left], outputs[right])
            print(f"T={t} positions 0..{t - 1} {left}/{right} last delta={err:.7g}")

    def test_ownership(self):
        cfg = self.cfg
        c = cfg.hidden_size
        per_layer = 4 * c**2 + 3 * c * cfg.intermediate_size + 2 * c
        count = cfg.vocab_size * c + cfg.num_layers * per_layer + c
        self.assertEqual(count, 4458752)
        for model in self.models.values():
            self.assertEqual(len(model.layers), cfg.num_layers)
            self.assertIs(model.io.embedding.weight, model.io.lm_head.weight)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            params = [p for _, p in model.layers.named_parameters(remove_duplicate=False)]
            self.assertEqual(len(params), 6 * cfg.num_layers)
            self.assertEqual(len({p.untyped_storage().data_ptr() for p in params}), len(params))
            for p in model.parameters():
                self.assertFalse(p.requires_grad)
                self.assertEqual(p.device, self.device)
                self.assertEqual(p.dtype, torch.float32)
        print("unique parameters", count, "per layer", per_layer)
        for tied in (True, False):
            model = DecoderModel(replace(cfg, tie_word_embeddings=tied), ReferenceAttention())
            for device in (self.device, torch.device("cpu")):
                model.to(device).requires_grad_(False)
                self.assertEqual(model.io.embedding.weight.device, device)
                self.assertEqual(model.io.embedding.weight is model.io.lm_head.weight, tied)
                self.assertFalse(any(p.requires_grad for p in model.parameters()))
                expected = count if tied else count + cfg.vocab_size * c
                self.assertEqual(sum(p.numel() for p in model.parameters()), expected)

    def test_prefix_and_state(self):
        ids = self.ids(2, 33)
        changed = ids.clone()
        changed[:, 17:] = (changed[:, 17:] + 1) % self.cfg.vocab_size
        for name, model in self.models.items():
            # Only configuration-derived RoPE tables should survive between calls.
            tables = {k: v.clone() for k, v in model.named_buffers()}
            self.assertEqual(set(tables), {f"layers.{i}.attention.rope.{fn}"
                                           for i in range(self.cfg.num_layers) for fn in ("sin", "cos")})
            y = model(ids)
            z = model(changed)
            prefix = self.close(y[:, :17], z[:, :17])
            future = (y[:, 17:] - z[:, 17:]).abs().max().item()
            self.assertGreater(future, 0.01)
            self.close(model(ids), y)
            self.assertEqual(set(dict(model.named_buffers())), set(tables))
            for key, buf in model.named_buffers():
                self.assertTrue(torch.equal(tables[key], buf))
            print(name, "prefix", prefix, "future", future)

    def test_stream(self):
        if self.device.type != "cuda":
            self.skipTest("Native stream test runs in the CUDA suite")
        model = self.models["native"]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            ids = self.ids(2, 17)
            out = model(ids, last_token_only=True) + 1
        stream.synchronize()
        ref = logits64(model, ids)[:, -1:] + 1
        print("native side stream", stream.cuda_stream, "max_abs", self.close(out, ref))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    ModelTests.device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.__version__, ModelTests.device, "seed", SEED, "atol", ATOL, "rtol", RTOL)
    with torch.no_grad(), torch.autocast(args.device, enabled=False):
        result = TextTestRunner(verbosity=2).run(defaultTestLoader.loadTestsFromTestCase(ModelTests))
    if args.device == "cpu":
        assert "integrations.pytorch.load_extension" not in sys.modules
        assert not hasattr(torch.ops.cudaoperator, "flash_attention")
        print("CPU finished without importing the extension loader or registering the native op")
    raise SystemExit(0 if result.wasSuccessful() else 1)
