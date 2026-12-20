"""Eager CUDA dispatcher acceptance. Run with python -m integrations.pytorch.validate_cached_ops."""
import json
from datetime import datetime, timezone

import torch

if __package__:
    from . import correctness as test
else:
    import correctness as test


LENGTHS = (1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 511, 512, 513, 1024, 2047, 2048)
SPLITS = (2, 3, 4, 7, 8, 16, 31, 32)
NAMES = ("cached_prefill", "cached_decode", "split_kv_decode")
PAD, SENTINEL = 33, -123456.
OPS = torch.ops.cudaoperator


def storage(x):
    return x.untyped_storage().data_ptr()


def metadata(x):
    return dict(shape=list(x.shape), stride=list(x.stride()), offset=x.storage_offset(),
                storage=storage(x), ptr=x.data_ptr(), contiguous=x.is_contiguous())


def version(x):
    if not x.is_inference():
        return x._version
    try:
        _ = x._version
    except RuntimeError as exc:
        assert "version counter" in str(exc)
        return None
    raise AssertionError("Inference tensor exposed a version counter")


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
    return test.reference_attention(q, k[:, :, :length], v[:, :, :length], prefill, torch.float64)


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


def numeric(rows):
    for i, length in enumerate(LENGTHS):
        h = (1, 4, 8, 4)[i % 4]
        capacity = (length, length+3, 2048)[i % 3]
        for prefill in (True, False):
            t = length if prefill else 1
            q, k, v = inputs(h, t, length, capacity)
            ref = reference(q, k, v, length, prefill)
            configs = [(NAMES[0], 0)] if prefill else [(NAMES[1], 1)] + [
                (NAMES[2], s) for s in sorted({SPLITS[i % len(SPLITS)], 32, 3})]
            for name, s in configs:
                run_case(rows, name, s, q, k, v, length, ref, "random")
    for mode, length, capacity, s in (("uneven", 5, 2048, 2), ("high", 65, 71, 7)):
        for name in NAMES:
            prefill = name == NAMES[0]
            q, k, v = inputs(4, length if prefill else 1, length, capacity, mode)
            ref = reference(q, k, v, length, prefill)
            if mode == "uneven" and not prefill:
                torch.testing.assert_close(ref, torch.full_like(ref, 6.))
            run_case(rows, name, s if name == NAMES[2] else int(not prefill), q, k, v, length, ref, mode)


def run_case(rows, name, s, q, k, v, length, ref, mode):
    op = getattr(OPS, name)
    _, h, t, _ = q.shape
    capacity = k.size(2)
    previous = None
    for poison in ((-10000, 10000) if length < capacity else (0,)):
        if poison:
            k[:, :, length:].fill_(poison)
            v[:, :, length:].fill_(-poison)
        xs = (q, k, v)
        saved = [x.clone() for x in xs]
        versions = [version(x) for x in xs]
        if s > 1:
            base, ws = scratch(h)
            before = base.clone()
            out = op(*xs, ws, length, s)
            check_scratch(before, base, h, s)
            check_output(out, *xs, ws)
        else:
            out = op(*xs, length)
            check_output(out, *xs)
        assert all(torch.equal(a, b) for a, b in zip(xs, saved))
        assert versions == [version(x) for x in xs]
        result = test.metrics(out, ref)
        row = dict(id=len(rows), op=name, H=h, T=t, L=length, P=capacity, S=s,
                   mode=mode, poison=poison, checks={name: result},
                   layout={n: metadata(x) for n, x in zip(("q", "k", "v", "out"), (*xs, out))})
        if s > 1:
            row["layout"]["workspace"] = metadata(ws)
        rows.append(row)
        assert result["status"] == "PASS", row
        if previous is not None:
            assert torch.equal(previous, out), row
        previous = out


def mutation_modes():
    observations = []
    for inference_tensor in (False, True):
        for context in (torch.enable_grad, torch.no_grad, torch.inference_mode):
            with torch.inference_mode(inference_tensor):
                xs = inputs(4, 1, 17, 41)
                base, ws = scratch(4)
                saved = base.clone()
                old_inputs = [x.clone() for x in xs]
            with context():
                before = [version(x) for x in (*xs, ws)]
                forbidden = inference_tensor and not torch.is_inference_mode_enabled()
                try:
                    out = OPS.split_kv_decode(*xs, ws, 17, 7)
                except RuntimeError as exc:
                    if not forbidden or "outside InferenceMode" not in str(exc):
                        raise
                    assert torch.equal(saved, base)
                else:
                    assert not forbidden
                    check_scratch(saved, base, 4, 7)
                    assert test.metrics(out, reference(*xs, 17, False))["status"] == "PASS"
                after = [version(x) for x in (*xs, ws)]
                assert before[:3] == after[:3]
                assert all(torch.equal(x, old) for x, old in zip(xs, old_inputs))
                if not inference_tensor:
                    assert after[3] == before[3] + 1
                observations.append(dict(inference_tensor=inference_tensor, mode=context.__name__,
                                         before=before, after=after, rejected=forbidden))
    return observations


def negative_cases():
    q, k, v = inputs(4, 1, 17, 41)
    _, w = scratch(4)
    required = 4*2*66
    rejected = {}
    split = OPS.split_kv_decode

    def reject(label, op, *args):
        tensors = [x for x in args if isinstance(x, torch.Tensor)]
        saved = [(x.clone(), version(x)) for x in tensors]
        try:
            op(*args)
        except (RuntimeError, NotImplementedError) as exc:
            rejected[label] = str(exc).splitlines()[0]
        else:
            raise AssertionError(f"Accepted {label}")
        for x, (old, counter) in zip(tensors, saved):
            assert torch.equal(x, old) and version(x) == counter, label

    reject("CPU", OPS.cached_decode, q.cpu(), k.cpu(), v.cpu(), 17)
    reject("mixed", OPS.cached_decode, q, k.cpu(), v, 17)
    reject("prefill length", OPS.cached_prefill, q, k, v, 17)
    reject("decode length", OPS.cached_decode, q.repeat(1, 1, 2, 1), k, v, 17)
    for length in (0, -1, 42, 2**40):
        reject(f"length {length}", split, q, k, v, w, length, 2)
    for s in (0, 1, 33, 2**40):
        reject(f"splits {s}", split, q, k, v, w, 17, s)
    reject("capacity", split, q, k[:, :, :0], v[:, :, :0], w, 1, 2)
    reject("batch", split, q.repeat(2, 1, 1, 1), k, v, w, 17, 2)
    reject("heads", split, q[:, :2], k, v, w, 17, 2)
    reject("zero heads", split, q[:, :0], k[:, :0], v[:, :0], w, 17, 2)
    reject("D", split, q[..., :32].contiguous(), k, v, w, 17, 2)
    reject("KV mismatch", split, q, k, v[:, :3], w, 17, 2)
    reject("KV overlap", split, q, k, k, w, 17, 2)
    reject("rank", split, q[0], k, v, w, 17, 2)
    reject("split T", split, q.repeat(1, 1, 2, 1), k, v, w, 17, 2)
    for i, x in enumerate((q, k, v, w)):
        for label, bad in (("grad", x.detach().requires_grad_()), ("negative", torch._neg_view(x)),
                           ("dtype", x.double()), ("stride", x.repeat_interleave(2, -1)[..., ::2])):
            args = [q, k, v, w]
            args[i] = bad
            reject(f"{label} {i}", split, *args, 17, 2)
    for label, bad in (("CPU", w.cpu()), ("view too small", w[:required-1]),
                       ("rank", w.view(1, -1)), ("K alias", k.view(-1)[:required]),
                       ("V alias", v.view(-1)[1:required+1])):
        reject("workspace " + label, split, q, k, v, bad, 17, 2)
    reject("Q alias", split, w[:256].view_as(q), k, v, w, 17, 2)
    reject("disjoint shared storage", split, w[:256].view_as(q), k, v, w[256:], 17, 2)
    reject("prefill negative", OPS.cached_prefill, torch._neg_view(q), k, v, 1)
    reject("decode negative", OPS.cached_decode, q, k, torch._neg_view(v), 17)
    # Recover with an exactly sized, offset view.
    y = split(q, k, v, w[:required], 17, 2)
    assert test.metrics(y, reference(q, k, v, 17, False))["status"] == "PASS"
    return rejected


def stream_reuse():
    stream = torch.cuda.Stream()
    assert stream != torch.cuda.default_stream()
    pending = []
    with torch.cuda.stream(stream):
        base, ws = scratch(4)
        ptr = ws.data_ptr()
        start = ws._version
        a = inputs(4, 1, 33, 2048)

        def enqueue(xs, length, s):
            before = base.clone()
            out = OPS.split_kv_decode(*xs, ws, length, s)
            pending.append((xs, length, s, before, base.clone(), out.clone()))
            assert ws.data_ptr() == ptr

        # Queue producers, kernels, consumers and snapshots without host readback.
        for length, s in ((33, 32), (17, 8), (512, 2), (129, 16), (33, 32)):
            enqueue(a if length == 33 else inputs(4, 1, length, 2048), length, s)
        # Four layer views of a single cache, all at the same decode position.
        rng = torch.Generator(device="cuda").manual_seed(test.SEED)
        layers = torch.randn(4, 2, 1, 4, 65, 64, device="cuda", generator=rng)
        for layer in layers.unbind():
            query = torch.randn(1, 4, 1, 64, device="cuda", generator=rng)
            enqueue((query, *layer.unbind()), 33, 8)
        q, k, v = inputs(4, 17, 17, 2048)
        prefill = OPS.cached_prefill(q, k, v, 17).clone()
        decode = OPS.cached_decode(q[:, :, -1:].contiguous(), k, v, 17).clone()
    stream.synchronize()
    assert ws._version == start + len(pending)
    ref = reference(q, k, v, 17, True)
    assert test.metrics(prefill, ref)["status"] == "PASS"
    assert test.metrics(decode, ref[:, :, -1:])["status"] == "PASS"
    errors = []
    for xs, length, s, before, after, y in pending:
        check_scratch(before, after, 4, s)
        result = test.metrics(y, reference(*xs, length, False))
        assert result["status"] == "PASS", result
        errors.append((length, s, result["max_abs"]))
    assert torch.equal(pending[0][-1], pending[4][-1])
    return dict(stream=stream.cuda_stream, ptr=ptr, calls=errors[:5], layers=errors[5:],
                version_delta=ws._version-start)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so validation assertions are enabled")
    torch.manual_seed(test.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    module = test.load_extension()
    assert module is test.load_extension()
    directory = test.BUILD / "cached_ops" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory.mkdir(parents=True)
    print("Results", directory)
    report = dict(torch=torch.__version__, device=torch.cuda.get_device_name(), seed=test.SEED,
                  atol=test.ATOL, rtol=test.RTOL, schemas={}, cases=[], status="FAIL")
    try:
        for name in NAMES:
            schema = getattr(OPS, name).default._schema
            assert torch._C._dispatch_has_kernel_for_dispatch_key(str(schema.name), "CUDA")
            writes = [a.name for a in schema.arguments if a.alias_info and a.alias_info.is_write]
            assert writes == (["workspace"] if name == NAMES[2] else [])
            assert schema.returns[0].alias_info is None
            report["schemas"][name] = str(schema)
            print(schema)
        with torch.autocast("cuda", enabled=False):
            report["mutation"] = mutation_modes()
            print("Mutation", report["mutation"])
            with torch.no_grad():
                report["rejected"] = negative_cases()
                print("Rejected", len(report["rejected"]))
                report["reuse"] = stream_reuse()
                print("Reuse", report["reuse"])
                numeric(report["cases"])
        report["summary"] = {}
        for name in NAMES:
            summary = test.summarize_reference(report["cases"], name)
            for key in ("actual_nan", "actual_inf"):
                summary[key] = sum(r["checks"][name][key] for r in report["cases"] if r["op"] == name)
            report["summary"][name] = summary
            print(name, summary)
        report["status"] = "PASS"
    finally:
        (directory / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("Cached operators PASS")


if __name__ == "__main__":
    main()
