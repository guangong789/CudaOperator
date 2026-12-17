"""Cached SDPA acceptance against the same decoder's full forward."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from unittest import TestCase, TextTestRunner, defaultTestLoader
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from .backends import NativeAttention, ReferenceAttention, SDPAAttention
from .config import ModelConfig
from .model import DecoderModel
from .runtime import RecoverableHostError, RequestState, RequestStatus
from .validate_attention import reference_parts, storage
from .validate_primitives import ATOL, RTOL, SEED, cpu64


class ScalarReads(TorchDispatchMode):
    """Count dispatcher-visible scalar extractions, not all possible synchronization."""

    def __init__(self):
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten._local_scalar_dense.default:
            self.count += 1
        return func(*args, **(kwargs or {}))


class CachedTests(TestCase):
    device = torch.device("cpu")

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(SEED)
        cls.cfg = ModelConfig()
        cls.model = DecoderModel(cls.cfg, SDPAAttention()).eval().to(cls.device)
        cls.ids = ((torch.arange(70, device=cls.device) * 71 + 13) % cls.cfg.vocab_size)[None]

    def request(self, capacity=40):
        return RequestState("test", self.cfg, capacity, self.device)

    def close(self, actual, expected):
        self.assertEqual(actual.device, self.device)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertFalse(actual.requires_grad)
        a, b = cpu64(actual), cpu64(expected)
        self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())
        torch.testing.assert_close(a, b, rtol=RTOL, atol=ATOL)
        return (a - b).abs().max().item()

    def snapshot(self, req):
        return [x.clone() for i in range(self.cfg.num_layers) for x in req.prefix(i)]

    def unchanged(self, req, old):
        for j, saved in enumerate(old):
            current = req.prefix(j // 2)[j % 2]
            self.assertTrue(torch.equal(current[:, :, :saved.size(2)], saved))

    def test_sequence(self):
        for prompt in (1, 15, 31, 63):
            req = self.request(70)
            ptr = storage(req.prefix(0)[0])
            for step in range(4):
                end = prompt + step
                start = req.committed_length
                old = self.snapshot(req)
                projections, positions, head = [], [], []
                with ExitStack() as hooks:
                    for layer in self.model.layers:
                        hooks.enter_context(layer.attention.qkv.register_forward_pre_hook(
                            lambda m, args: projections.append(args[0])))
                        hooks.enter_context(layer.attention.rope.register_forward_pre_hook(
                            lambda m, args: positions.append(args[2])))
                    hooks.enter_context(self.model.io.lm_head.register_forward_pre_hook(
                        lambda m, args: head.append(args[0].size(1))))
                    out = self.model.forward_cached(self.ids[:, start:end], req)
                full = self.model(self.ids[:, :end])
                err = self.close(out, full[:, start:])
                self.assertEqual(head, [end - start])
                self.assertEqual(positions, [range(start, end)] * self.cfg.num_layers)
                self.assertEqual(len(projections), self.cfg.num_layers)
                self.assertIs(req.status, RequestStatus.READY)
                self.assertEqual(req.committed_length, end)
                self.unchanged(req, old)
                kv_err = 0
                for i, x in enumerate(projections):
                    self.assertEqual(x.shape, (1, end - start, self.cfg.hidden_size))
                    # Independent CPU FP64 projections and indexed split-half rotation.
                    _, k, v = reference_parts(self.model.layers[i].attention, x,
                                              torch.arange(start, end))
                    for view, expected in zip(req.prefix(i), (k, v)):
                        self.assertEqual(storage(view), ptr)
                        self.assertEqual(view.stride(1), 70 * self.cfg.head_dim)
                        kv_err = max(kv_err, self.close(view[:, :, start:end], expected))
                print(f"prompt={prompt} end={end} q={end-start} logits={err:.7g} kv={kv_err:.7g}")

    def test_visible_storage(self):
        a, b = self.request(), self.request()
        k = torch.zeros(1, 4, 2, 64, device=self.device)
        ctx, other = a.begin_append(2), b.begin_append(2)
        with self.assertRaises(RuntimeError):
            a.visible_storage(ctx, 0)
        a.write(ctx, 0, k, k)
        keys, values, length = a.visible_storage(ctx, 0)
        self.assertEqual(length, 2)
        self.assertEqual(a.prefix(0)[0].size(2), 0)
        for x in (keys, values):
            self.assertEqual(x.shape, (1, 4, 40, 64))
            self.assertTrue(x.is_contiguous())
            self.assertEqual(storage(x), storage(a.prefix(0)[0]))
        with self.assertRaises(RuntimeError):
            a.visible_storage(ctx, 1)
        with self.assertRaises(RuntimeError):
            a.visible_storage(other, 0)
        for index in (-1, 4):
            with self.assertRaises(ValueError):
                a.visible_storage(ctx, index)
        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.assertRaisesRegex(RuntimeError, "host thread"):
                pool.submit(a.visible_storage, ctx, 0).result()
        a.abort(ctx)
        with self.assertRaises(RuntimeError):
            a.visible_storage(ctx, 0)
        retry = a.begin_append(2)
        a.write(retry, 0, k, k)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            a.visible_storage(ctx, 0)
        a.fail()
        with self.assertRaises(RuntimeError):
            a.visible_storage(retry, 0)
        b.abort(other)

    def test_tail_and_last_token(self):
        outputs = []
        for sentinel in (-10000., 10000.):
            req = self.request()
            # Poison unused slots through an aborted write, never via a borrowed view.
            ctx = req.begin_append(40)
            data = torch.full((1, 4, 40, 64), sentinel, device=self.device)
            for i in range(self.cfg.num_layers):
                req.write(ctx, i, data, data)
            req.abort(ctx)
            head = []
            with patch.object(F, "scaled_dot_product_attention",
                              wraps=F.scaled_dot_product_attention) as sdpa, \
                    self.model.io.lm_head.register_forward_pre_hook(
                        lambda m, args: head.append(args[0].size(1))):
                prompt = self.model.forward_cached(self.ids[:, :17], req, last_token_only=True)
                token = self.model.forward_cached(self.ids[:, 17:18], req, last_token_only=True)
            self.assertEqual(head, [1, 1])
            self.assertEqual(sdpa.call_count, 2 * self.cfg.num_layers)
            for j, call in enumerate(sdpa.call_args_list):
                prefill = j < self.cfg.num_layers
                self.assertIs(call.kwargs["is_causal"], prefill)
                for x in call.args[1:3]:
                    self.assertEqual(x.size(2), 17 if prefill else 18)
                    self.assertEqual(storage(x), storage(req.prefix(0)[0]))
                    self.assertEqual(x.stride(1), 40 * 64)
            self.close(prompt, self.model(self.ids[:, :17], last_token_only=True))
            self.close(token, self.model(self.ids[:, :18], last_token_only=True))
            outputs.append((prompt, token))
        print("tail deltas", [self.close(x, y) for x, y in zip(*outputs)])

    def test_failures_and_retry(self):
        for stage, module, written in (("layer", self.model.layers[1], 2),
                                       ("head", self.model.io.lm_head, self.cfg.num_layers)):
            req = self.request()
            self.model.forward_cached(self.ids[:, :16], req)
            old = self.snapshot(req)

            def recoverable(m, args, out):
                self.assertEqual(req.committed_length, 16)
                self.assertEqual(req.active.written_layers, set(range(written)))
                raise RecoverableHostError(stage)

            with module.register_forward_hook(recoverable), self.assertRaises(RecoverableHostError):
                self.model.forward_cached(self.ids[:, 30:31], req)
            self.assertIsNone(req.active)
            self.assertEqual(req.committed_length, 16)
            self.assertIs(req.status, RequestStatus.READY)
            self.unchanged(req, old)
            out = self.model.forward_cached(self.ids[:, 16:17], req)
            self.assertEqual(req.committed_length, 17)
            print(stage, "retry", self.close(out, self.model(self.ids[:, :17], last_token_only=True)))

    def test_unknown_failure(self):
        req = self.request()
        self.model.forward_cached(self.ids[:, :17], req)

        def unknown(m, args):
            raise RuntimeError("unknown execution failure")

        with self.model.final_norm.register_forward_pre_hook(unknown), self.assertRaisesRegex(
                RuntimeError, "unknown execution failure"):
            self.model.forward_cached(self.ids[:, 17:18], req)
        self.assertIs(req.status, RequestStatus.FAILED)
        self.assertIsNone(req.active)
        self.assertEqual(req.committed_length, 17)
        with self.assertRaises(RuntimeError):
            self.model.forward_cached(self.ids[:, 17:18], req)

    def test_position_limit(self):
        limit = self.cfg.max_position_embeddings
        ids = ((torch.arange(limit, device=self.device) * 71 + 13) % self.cfg.vocab_size)[None]
        req = self.request(limit)
        self.model.forward_cached(ids[:, :-1], req, last_token_only=True)
        out = self.model.forward_cached(ids[:, -1:], req, last_token_only=True)
        print("position", limit - 1, "delta", self.close(out, self.model(ids, last_token_only=True)))
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.model.forward_cached(ids[:, -1:], req)
        self.assertIs(req.status, RequestStatus.READY)
        self.assertEqual(req.committed_length, limit)

    def test_boundaries(self):
        req = self.request(3)
        ids = self.ids[:, :2]
        with patch.object(req, "write", wraps=req.write) as write:
            for bad in (ids.float(), ids[:, :0], ids[0], ids.expand(2, -1),
                        ids + self.cfg.vocab_size, -ids, ids.to("meta")):
                with self.assertRaises((ValueError, TypeError)):
                    self.model.forward_cached(bad, req)
                self.assertIs(req.status, RequestStatus.READY)
            write.assert_not_called()
        other = RequestState("other", replace(self.cfg, rope_theta=5000), 3, self.device)
        with self.assertRaises(ValueError):
            self.model.forward_cached(ids, other)
        self.model.forward_cached(ids.int(), req)
        with self.assertRaises(ValueError):
            self.model.forward_cached(ids, req)
        self.model.forward_cached(ids[:, :1], req)
        old = self.snapshot(req)
        with patch.object(req, "write", wraps=req.write) as write:
            with self.assertRaisesRegex(ValueError, "capacity"):
                self.model.forward_cached(ids[:, :1], req)
            write.assert_not_called()
        self.assertEqual(req.committed_length, 3)
        self.unchanged(req, old)
        for backend in (ReferenceAttention(), NativeAttention()):
            model = DecoderModel(self.cfg, backend).to(self.device)
            fresh = self.request()
            with self.assertRaises(NotImplementedError):
                model.forward_cached(ids, fresh)
            self.assertIs(fresh.status, RequestStatus.READY)

    def test_backend_contract(self):
        backend = SDPAAttention()
        cache = torch.zeros(1, 4, 8, 64, device=self.device)
        q = cache[:, :, :1]
        for length in (0, -1, True, 9, 1.5):
            with self.assertRaises(ValueError):
                backend.forward_cached(q, cache, cache, kv_len=length)
        for bad in (q[0], q.double(), q[:, :1], q.expand(2, -1, -1, -1),
                    cache[:, :, :2], cache, q.clone().requires_grad_()):
            with self.assertRaises((ValueError, TypeError)):
                backend.forward_cached(bad, cache, cache, kv_len=3)
        for bad in (cache[:, :, :4], cache.half(), cache.to("meta"), cache[:, :, :, :32]):
            with self.assertRaises((ValueError, TypeError)):
                backend.forward_cached(q, bad, bad, kv_len=3)
        rope = self.model.layers[0].attention.rope
        limit = self.cfg.max_position_embeddings
        rope(q, q, range(limit - 1, limit))
        for ids in (range(limit, limit + 1), range(-1, 0), range(2), range(0, 2, 2)):
            with self.assertRaises(ValueError):
                rope(q, q, ids)

    def test_scalar_reads(self):
        req = self.request()
        ids = self.ids[:, :5]
        with ScalarReads() as full:
            self.model(ids)
        with ScalarReads() as prompt:
            self.model.forward_cached(ids, req)
        with ScalarReads() as decode:
            self.model.forward_cached(self.ids[:, 5:6], req)
        print("scalar reads full/prefill/decode", full.count, prompt.count, decode.count)

    def test_stream(self):
        if self.device.type != "cuda":
            self.skipTest("CUDA stream ordering requires CUDA")
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            req = self.request()
            prefill = self.model.forward_cached(self.ids[:, :32], req)
            token = self.model.forward_cached(self.ids[:, 32:33], req)
            ctx = req.begin_append(1)
            k = torch.zeros(1, 4, 1, 64, device=self.device)
            req.write(ctx, 0, k, k)
        with self.assertRaisesRegex(RuntimeError, "CUDA stream"):
            req.visible_storage(ctx, 0)
        with torch.cuda.stream(stream):
            req.abort(ctx)
        stream.synchronize()
        with self.assertRaisesRegex(RuntimeError, "CUDA stream"):
            self.model.forward_cached(self.ids[:, 33:34], req)
        print("side stream", self.close(prefill, self.model(self.ids[:, :32])),
              self.close(token, self.model(self.ids[:, :33], last_token_only=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    CachedTests.device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.__version__, CachedTests.device, "seed", SEED, "atol", ATOL, "rtol", RTOL)
    with torch.no_grad(), torch.autocast(args.device, enabled=False):
        result = TextTestRunner(verbosity=2).run(defaultTestLoader.loadTestsFromTestCase(CachedTests))
    raise SystemExit(0 if result.wasSuccessful() else 1)
