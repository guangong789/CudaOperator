"""M07.2 final acceptance against full-history greedy recomputation."""
import argparse
from unittest import TestCase, TextTestRunner, defaultTestLoader
from unittest.mock import patch

import torch

from .backends import NativeAttention, SDPAAttention
from .config import ModelConfig
from .engine import GenerationResult, InferenceEngine
from .model import DecoderModel
from .runtime import RecoverableHostError, RequestStatus
from .validate_attention import storage
from .validate_cached import ScalarReads
from .validate_primitives import ATOL, RTOL, SEED, cpu64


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


class EngineTests(TestCase):
    device = torch.device("cpu")

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(SEED)
        cls.cfg = ModelConfig()
        cls.model = DecoderModel(cls.cfg, SDPAAttention()).to(cls.device).eval()

    def setUp(self):
        self.engine = InferenceEngine(self.model)

    def prompt(self, length, offset=13):
        return ((torch.arange(length, device=self.device) * 71 + offset) % self.cfg.vocab_size)[None]

    def observe(self, prompt, **options):
        """Record the actual model boundary without adding a public request handle."""
        steps = []
        cached = self.model.forward_cached

        def record(ids, request, *, last_token_only):
            self.assertTrue(last_token_only)
            before = request.committed_length
            logits = cached(ids, request, last_token_only=last_token_only)
            self.assertIs(request.status, RequestStatus.READY)
            self.assertIsNone(request.active)
            ptr = storage(request.prefix(0)[0])
            steps.append((request, ptr, before, request.committed_length, ids, logits))
            return logits

        with patch.object(self.model, "forward_cached", side_effect=record):
            result = self.engine.generate(prompt, **options)
        p, g = prompt.size(1), result.generated_count
        self.assertEqual(result.prompt_length, p)
        self.assertEqual(len(steps), g)
        self.assertEqual(result.committed_length, p + g - 1 if g else 0)
        for i, (req, ptr, before, after, ids, scores) in enumerate(steps):
            self.assertIs(req, steps[0][0])
            self.assertEqual(ptr, steps[0][1])
            self.assertIs(req.status, RequestStatus.FINISHED)
            self.assertEqual(before, p + i - 1 if i else 0)
            self.assertEqual(after, p + i)
            self.assertEqual(ids.shape, (1, 1 if i else p))
            if i:
                self.assertEqual(ids.item(), result.generated_token_ids[i - 1])
            else:
                self.assertTrue(torch.equal(ids, prompt))
            self.assertEqual(scores.shape, (1, 1, self.cfg.vocab_size))
            self.assertFalse(scores.requires_grad)
        return result, steps

    def compare(self, p, budget, capacity=None):
        prompt = self.prompt(p)
        actual, steps = self.observe(prompt, max_new_tokens=budget, capacity=capacity)
        expected, scores = greedy_reference(self.model, prompt, budget)
        self.assertEqual(actual.stop_reason, "MAX_NEW_TOKENS")
        self.assertEqual(actual.generated_count, budget)
        errors, margins = [], []
        for i, ref in enumerate(scores):
            logits = cpu64(steps[i][-1])
            self.assertTrue(torch.isfinite(logits).all() and torch.isfinite(ref).all())
            top = ref.flatten().topk(2).values
            margins.append((top[0] - top[1]).item())
            errors.append((logits - ref).abs().max().item())
            detail = f"P={p} step={i+1} margin={margins[-1]} max_abs={errors[-1]}"
            self.assertEqual(actual.generated_token_ids[i], expected[i], detail)
            torch.testing.assert_close(logits, ref, rtol=RTOL, atol=ATOL, msg=detail)
        print(f"P={p} G={budget} inputs={[s[4].size(1) for s in steps]} "
              f"kv={[s[3] for s in steps]} ids={expected} max_abs={max(errors):.7g} "
              f"min_margin={min(margins):.7g}")

    def test_greedy(self):
        for p, budget in ((1, 1), (1, 4), (15, 4), (31, 4), (63, 4)):
            with self.subTest(prompt=p, budget=budget):
                self.compare(p, budget)

    def test_zero(self):
        with patch("integrations.inference.engine.RequestState") as create:
            result, steps = self.observe(self.prompt(5), max_new_tokens=0)
            self.assertEqual(result, GenerationResult((), "MAX_NEW_TOKENS", 5, 0))
            self.assertFalse(steps)
            create.assert_not_called()

    def test_eos(self):
        # Include EOS in the prompt too. Only a newly selected EOS should stop generation.
        prompt = self.prompt(5, offset=0)
        for scripted, budget in (((0,), 5), ((7, 11, 0), 5), ((7, 0), 2)):
            targets = iter(scripted)

            def controlled_head(module, args, output):
                forced = torch.full_like(output, -1)
                forced[..., next(targets)] = 1
                return forced

            with self.model.io.lm_head.register_forward_hook(controlled_head):
                result, steps = self.observe(prompt, max_new_tokens=budget, eos_token_id=0)
            self.assertEqual(result.generated_token_ids, scripted)
            self.assertEqual(result.stop_reason, "EOS")
            print("EOS", scripted, "calls", len(steps), "KV", result.committed_length)

    def test_capacity_and_positions(self):
        limit = self.cfg.max_position_embeddings
        self.compare(5, 3, capacity=7)
        self.compare(5, 3, capacity=19)
        self.compare(limit - 1, 2, capacity=limit)
        self.compare(limit, 1)
        with patch("integrations.inference.engine.RequestState") as create:
            for p, budget, cap in ((5, 3, 6), (limit, 2, None), (limit + 1, 0, None)):
                with self.assertRaises(ValueError):
                    self.engine.generate(self.prompt(p), max_new_tokens=budget,
                                         capacity=cap, eos_token_id=0)
            create.assert_not_called()

    def test_invalid_inputs(self):
        ids = self.prompt(3)
        with patch("integrations.inference.engine.RequestState") as create:
            for bad in (ids[0], ids[:, :0], ids.expand(2, -1), ids.float(), ids.to("meta"),
                        ids + self.cfg.vocab_size, -ids):
                for budget in (0, 1):
                    with self.assertRaises((TypeError, ValueError)):
                        self.engine.generate(bad, max_new_tokens=budget)
            for field, invalid in (("max_new_tokens", (-1, True, 1.5)),
                                   ("capacity", (0, -1, False, 3.0, 2049)),
                                   ("eos_token_id", (-1, True, 0.1, self.cfg.vocab_size))):
                for value in invalid:
                    options = {"max_new_tokens": 1, field: value}
                    with self.assertRaises((TypeError, ValueError)):
                        self.engine.generate(ids, **options)
            create.assert_not_called()
        with self.assertRaises(NotImplementedError):
            InferenceEngine(DecoderModel(self.cfg, NativeAttention()))

    def test_isolation(self):
        def tensors():
            return dict(list(self.model.named_parameters()) + list(self.model.named_buffers()))

        before = {name: t.clone() for name, t in tensors().items()}
        a, b = self.prompt(17), self.prompt(6, offset=99).int()
        runs = [self.observe(ids, max_new_tokens=3) for ids in (a, b, a)]
        self.assertEqual(runs[0][0], runs[2][0])
        # Retain all requests so a legal allocator reuse cannot confound pointer identity.
        self.assertEqual(len({steps[0][0] for _, steps in runs}), 3)
        self.assertEqual(len({steps[0][1] for _, steps in runs}), 3)
        for left, right in zip(runs[0][1], runs[2][1]):
            torch.testing.assert_close(left[-1], right[-1], rtol=RTOL, atol=ATOL)
        after = tensors()
        self.assertEqual(before.keys(), after.keys())
        for name, value in before.items():
            self.assertTrue(torch.equal(after[name], value), name)
        self.assertIs(self.model.io.embedding.weight, self.model.io.lm_head.weight)
        self.assertIsNone(self.engine._active)

    def test_ownership(self):
        other = InferenceEngine(DecoderModel(self.cfg, SDPAAttention()).to(self.device).eval())
        self.assertFalse(torch.equal(self.model.io.embedding.weight, other.model.io.embedding.weight))
        ids = self.prompt(2)
        first, second = self.engine._step, other._step

        def exercise(first_ids, a):
            with self.assertRaisesRegex(RuntimeError, "active generation"):
                self.engine.generate(ids, max_new_tokens=1)
            with self.assertRaises(AttributeError):
                self.engine.model = other.model

            def nested(second_ids, b):
                self.assertEqual(a.request_id, b.request_id)
                for step, foreign in ((first, b), (second, a)):
                    with self.assertRaisesRegex(RuntimeError, "Foreign"):
                        step(ids, foreign)
                return second(second_ids, b)

            with patch.object(other, "_step", side_effect=nested):
                other.generate(ids, max_new_tokens=1)
            return first(first_ids, a)

        with patch.object(self.engine, "_step", side_effect=exercise):
            self.engine.generate(ids, max_new_tokens=1)

    def test_failure(self):
        ids = self.prompt(4)
        for error, status in ((RecoverableHostError, RequestStatus.READY),
                              (RuntimeError, RequestStatus.FAILED)):
            calls = []

            def fail_decode(module, args, output):
                req = self.engine._active
                calls.append(req)
                if len(calls) == 2:
                    raise error("injected decode error")

            with self.model.layers[1].register_forward_hook(fail_decode):
                with self.assertRaisesRegex(error, "injected decode error"):
                    self.engine.generate(ids, max_new_tokens=4)
            self.assertEqual(len(calls), 2)
            self.assertIs(calls[-1].status, status)
            self.assertIsNone(calls[-1].active)
            self.assertEqual(calls[-1].committed_length, 4)
            self.assertIsNone(self.engine._active)

        step = self.engine._step
        seen = []

        def after_commit(inputs, request):
            seen.append(request)
            step(inputs, request)
            raise RuntimeError("post-commit error")

        with patch.object(self.engine, "_step", side_effect=after_commit):
            with self.assertRaisesRegex(RuntimeError, "post-commit error"):
                self.engine.generate(ids, max_new_tokens=2)
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0].status, RequestStatus.FAILED)
        self.assertEqual(seen[0].committed_length, 4)
        self.compare(4, 2)

    def test_stream(self):
        if self.device.type != "cuda":
            self.skipTest("CUDA stream ordering requires CUDA")
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        step = self.engine._step
        scores = []

        def record(ids, request):
            self.assertEqual(request.stream, stream)
            scores.append(step(ids, request))
            return scores[-1]

        with torch.cuda.stream(stream):
            ids = self.prompt(31)
            with patch.object(self.engine, "_step", side_effect=record), ScalarReads() as reads:
                result = self.engine.generate(ids, max_new_tokens=4)
        stream.synchronize()
        expected, reference = greedy_reference(self.model, ids, 4)
        self.assertEqual(result.generated_token_ids, expected)
        self.assertEqual(len(scores), 4)
        for actual, ref in zip(scores, reference):
            torch.testing.assert_close(cpu64(actual), ref, rtol=RTOL, atol=ATOL)
        print("non-default stream generation scalar reads", reads.count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    EngineTests.device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.__version__, EngineTests.device, "seed", SEED, "atol", ATOL, "rtol", RTOL)
    with torch.no_grad(), torch.autocast(args.device, enabled=False):
        result = TextTestRunner(verbosity=2).run(defaultTestLoader.loadTestsFromTestCase(EngineTests))
    raise SystemExit(0 if result.wasSuccessful() else 1)
