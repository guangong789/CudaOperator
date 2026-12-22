"""Static KV and request acceptance. Run as a module with --device cpu or cuda."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from unittest import TestCase, TextTestRunner, defaultTestLoader

import torch

from ..config import ModelConfig
from ..runtime import RequestState, RequestStatus, StaticKVCache


CFG = ModelConfig()
L, H, D = CFG.num_layers, CFG.num_kv_heads, CFG.head_dim
CAP = 7


def pointer(x):
    return x.untyped_storage().data_ptr()


def inputs(device, layer, tag, length):
    # Interleaved K/V in token-major order. Both BHND views have feature stride 2.
    base = tag * 100000 + layer * 10000
    data = torch.arange(length * H * D * 2, device=device, dtype=torch.float32) + base
    data = data.view(1, length, H, D, 2).transpose(1, 2)
    return data.unbind(-1)


def expected(layer, chunks):
    """Independent CPU addressing for each head, token and channel, including K/V parity."""
    result = torch.empty(1, H, sum(n for _, n in chunks), D, dtype=torch.float32)
    pos = 0
    for tag, length in chunks:
        for token in range(length):
            for head in range(H):
                base = tag * 100000 + layer * 10000 + (token * H + head) * D * 2
                result[0, head, pos] = base + 2 * torch.arange(D)
            pos += 1
    return result, result + 1


class RuntimeTests(TestCase):
    device = torch.device("cpu")

    def request(self):
        return RequestState("example", CFG, CAP, self.device)

    def append(self, request, tag, length):
        ctx = request.begin_append(length)
        self.assertIs(request.active, ctx)
        self.assertIs(request.status, RequestStatus.APPENDING)
        self.assertEqual((ctx.start, ctx.append_length, ctx.target_length),
                         (request.committed_length, length, request.committed_length + length))
        for layer in reversed(range(L)):
            k, v = inputs(self.device, layer, tag, length)
            self.assertFalse(k.is_contiguous() or v.is_contiguous())
            request.write(ctx, layer, k, v)
            self.assertEqual(ctx.written_layers, set(range(layer, L)))
            self.assertEqual(request.committed_length, ctx.start)
            self.assertEqual(request.prefix(layer)[0].size(2), ctx.start)
        request.commit(ctx)
        self.assertEqual(request.committed_length, ctx.target_length)
        self.assertIsNone(request.active)
        self.assertIs(request.status, RequestStatus.READY)
        return ctx

    def snapshot(self, request):
        return [tuple(t.clone() for t in request.prefix(i)) for i in range(L)]

    def verify(self, snapshot, chunks):
        for i, pair in enumerate(snapshot):
            for actual, ref in zip(pair, expected(i, chunks)):
                torch.testing.assert_close(actual.cpu(), ref, rtol=0, atol=0)

    def test_physical_layout(self):
        with torch.inference_mode():
            cache = StaticKVCache(CFG, CAP, self.device)
        root = cache.storage_for_layer(0)[0]
        block = H * CAP * D
        self.assertEqual(root.untyped_storage().nbytes(), L * 2 * block * 4)
        for i in range(L):
            full = cache.storage_for_layer(i)
            part = cache.prefix(i, 3)
            for kv, (x, y) in enumerate(zip(full, part)):
                self.assertTrue(x.is_contiguous())
                self.assertFalse(y.is_contiguous())
                for view, length in ((x, CAP), (y, 3)):
                    self.assertEqual(view.shape, (1, H, length, D))
                    self.assertEqual(view.stride(), (block, CAP * D, D, 1))
                    self.assertEqual(view.storage_offset(), (2 * i + kv) * block)
                    self.assertEqual(pointer(view), pointer(root))
                    self.assertEqual(view.dtype, torch.float32)
                    self.assertEqual(view.device, self.device)
        cache.write(0, 0, *inputs(self.device, 0, 1, 3))
        self.verify([cache.prefix(0, 3)], [(1, 3)])

    def test_history_and_capacity(self):
        req = self.request()
        self.assertEqual(req.request_id, "example")
        self.assertIs(req.status, RequestStatus.READY)
        self.assertIsNone(req.active)
        self.assertEqual(req.committed_length, 0)
        empty = req.prefix(0)[0]
        self.assertEqual(empty.shape, (1, H, 0, D))
        ptr = pointer(empty)
        chunks = [(1, 3), (2, 1), (3, 3)]
        snapshots = []
        for tag, length in chunks:
            self.append(req, tag, length)
            for i in range(L):
                for x in req.prefix(i):
                    self.assertEqual(pointer(x), ptr)
            snapshots.append(self.snapshot(req))
        self.assertEqual(req.committed_length, CAP)
        with self.assertRaises(ValueError):
            req.begin_append(1)
        self.assertIs(req.status, RequestStatus.READY)
        for end, snap in enumerate(snapshots, 1):
            self.verify(snap, chunks[:end])

    def test_abort_overwrite(self):
        req = self.request()
        self.append(req, 1, 2)
        ctx = req.begin_append(4)
        try:
            for layer in (0, 2):
                req.write(ctx, layer, *inputs(self.device, layer, 2, 4))
            raise ArithmeticError("injected host failure")
        except ArithmeticError:
            req.abort(ctx)
        self.assertEqual(ctx.written_layers, {0, 2})
        self.assertIs(req.status, RequestStatus.READY)
        self.assertIsNone(req.active)
        self.assertEqual(req.committed_length, 2)
        history = self.snapshot(req)
        retry = self.append(req, 3, 4)
        self.assertEqual(retry.start, ctx.start)
        self.assertIsNot(retry, ctx)
        self.verify(history, [(1, 2)])
        self.verify(self.snapshot(req), [(1, 2), (3, 4)])

    def test_short_retry_hides_stale_tail(self):
        req = self.request()
        ctx = req.begin_append(CAP)
        for layer in range(L):
            req.write(ctx, layer, *inputs(self.device, layer, 1, CAP))
        # Even a complete set of writes cannot publish a failed forward.
        req.abort(ctx)
        self.assertEqual(req.committed_length, 0)
        self.append(req, 2, 1)
        short = self.snapshot(req)
        self.append(req, 3, CAP - 1)
        final = self.snapshot(req)
        self.verify(short, [(2, 1)])
        self.verify(final, [(2, 1), (3, CAP - 1)])

    def test_context_and_isolation(self):
        a, b = self.request(), self.request()  # Same request_id is not an identity check.
        self.assertNotEqual(pointer(a.prefix(0)[0]), pointer(b.prefix(0)[0]))
        old = a.begin_append(2)
        a.abort(old)
        ctx, other = a.begin_append(2), b.begin_append(2)
        k, v = inputs(self.device, 0, 1, 2)
        for field in ("start", "append_length", "target_length", "written_layers"):
            with self.assertRaises(FrozenInstanceError):
                setattr(ctx, field, 99)
        self.assertIsInstance(ctx.written_layers, frozenset)
        for invalid in (old, other, replace(ctx)):
            for op in (a.commit, a.abort, lambda c: a.write(c, 0, k, v)):
                with self.assertRaisesRegex(RuntimeError, "stale"):
                    op(invalid)
        a.write(ctx, 0, k, v)
        for op in (lambda: a.begin_append(1), lambda: a.write(ctx, 0, k, v),
                   lambda: a.commit(ctx), a.finish):
            with self.assertRaises(RuntimeError):
                op()
        self.assertEqual(ctx.written_layers, {0})
        self.assertFalse(other.written_layers)
        for layer in range(1, L):
            a.write(ctx, layer, *inputs(self.device, layer, 1, 2))
        a.commit(ctx)
        self.assertEqual(b.committed_length, 0)
        self.assertIs(b.active, other)
        b.abort(other)
        self.append(b, 2, 3)
        new = a.begin_append(1)
        with self.assertRaises(RuntimeError):
            a.commit(ctx)
        a.abort(new)
        self.verify(self.snapshot(a), [(1, 2)])
        self.verify(self.snapshot(b), [(2, 3)])

    def test_bounds_and_metadata(self):
        for cap in (0, -1, True, CFG.max_position_embeddings + 1):
            with self.assertRaises((ValueError, TypeError)):
                StaticKVCache(CFG, cap, self.device)
        with self.assertRaises(ValueError):
            RequestState("gqa", replace(CFG, num_kv_heads=2), CAP, self.device)
        cache = StaticKVCache(CFG, CAP, self.device)
        k, v = inputs(self.device, 0, 1, 2)
        for start in (-1, CAP - 1, CAP):
            with self.assertRaises(ValueError):
                cache.write(0, start, k, v)
        for length in (-1, CAP + 1):
            with self.assertRaises(ValueError):
                cache.prefix(0, length)
        req = self.request()
        for n in (0, -1, True, 1.5, CAP + 1):
            with self.assertRaises((ValueError, TypeError)):
                req.begin_append(n)
        ctx = req.begin_append(2)
        for layer in (-1, L, True, 1.0):
            with self.assertRaises((ValueError, TypeError)):
                req.write(ctx, layer, k, v)
            with self.assertRaises((ValueError, TypeError)):
                req.prefix(layer)
        wrong = torch.empty_like(v, device="cpu" if v.is_cuda else "meta")
        for bad in (v[0], v.expand(2, -1, -1, -1), v[:, :1], v[:, :, :1],
                    v[..., :-1], v.half(), wrong):
            for pair in ((k, bad), (bad, bad)):
                with self.assertRaises((ValueError, TypeError)):
                    req.write(ctx, 0, *pair)
        self.assertFalse(ctx.written_layers)
        req.abort(ctx)
        self.append(req, 2, 2)
        self.verify(self.snapshot(req), [(2, 2)])

    def test_terminal(self):
        for status in (RequestStatus.FINISHED, RequestStatus.FAILED):
            req = self.request()
            self.append(req, 1, 2)
            if status == RequestStatus.FAILED:
                ctx = req.begin_append(1)
                req.write(ctx, 1, *inputs(self.device, 1, 2, 1))
                req.fail()
                with self.assertRaises(RuntimeError):
                    req.abort(ctx)
            else:
                req.finish()
            for op in (lambda: req.begin_append(1), req.finish, req.fail, lambda: req.prefix(0)):
                with self.assertRaises(RuntimeError):
                    op()
            self.assertIs(req.status, status)
            self.assertIsNone(req.active)
            self.assertEqual(req.committed_length, 2)

    def test_owner_thread(self):
        req = self.request()
        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.assertRaisesRegex(RuntimeError, "host thread"):
                pool.submit(req.begin_append, 1).result()
        self.assertIs(req.status, RequestStatus.READY)

    def test_cuda_stream(self):
        if self.device.type != "cuda":
            self.skipTest("CUDA stream ordering requires CUDA")
        stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(stream):
            req = self.request()
            self.assertEqual(req.stream, stream)
        with self.assertRaisesRegex(RuntimeError, "CUDA stream"):
            req.begin_append(1)
        with torch.cuda.stream(stream):
            self.append(req, 1, 3)
            first = self.snapshot(req)
            ctx = req.begin_append(2)
            k, v = inputs(self.device, 0, 2, 2)
        for op in (lambda: req.prefix(0), lambda: req.write(ctx, 0, k, v),
                   lambda: req.commit(ctx), lambda: req.abort(ctx), req.fail):
            with self.assertRaisesRegex(RuntimeError, "CUDA stream"):
                op()
        with torch.cuda.stream(stream):
            req.abort(ctx)
            self.append(req, 3, 2)
            final = self.snapshot(req)
            req.finish()
        stream.synchronize()
        self.verify(first, [(1, 3)])
        self.verify(final, [(1, 3), (3, 2)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    RuntimeTests.device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    print(torch.__version__, RuntimeTests.device, "capacity", CAP)
    with torch.no_grad():
        result = TextTestRunner(verbosity=2).run(defaultTestLoader.loadTestsFromTestCase(RuntimeTests))
    raise SystemExit(0 if result.wasSuccessful() else 1)
