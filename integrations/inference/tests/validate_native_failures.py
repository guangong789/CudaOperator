"""D3 request ownership and transaction checks. Inject only synchronous host errors."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from unittest.mock import patch

import torch

from ..engine import InferenceEngine
from ..runtime import RecoverableHostError, RequestState, RequestStatus
from ...testing.dispatcher_trace import ScalarReads
from ...testing.inference_support import CFG, DEVICE, SIZE, metrics, reject, tokens


def request(capacity=8, config=CFG):
    return RequestState("same", config, capacity, DEVICE, workspace=torch.empty(SIZE, device=DEVICE))


def pointers(req):
    return req._cache._storage.data_ptr(), req._workspace.data_ptr()


def terminal(req, status, ctx):
    assert req.status is status and req.active is None
    with reject(RuntimeError):
        req.begin_append(1)
    with reject(RuntimeError):
        req.borrow_workspace(ctx)


def isolation(model):
    engine = InferenceEngine(model)
    params = [*model.parameters(), *model.buffers()]
    before = [x.clone() for x in params]
    step = engine._step
    held, logits, rows = [], [], []

    def record(ids, req):
        if not req.committed_length:
            held.append(req)
            logits.append([])
            # Use distinct finite contents even for the two identical prompts.
            req._cache._storage.fill_(len(held) * 1000.)
            req._workspace.fill_(-len(held) * 1000.)
        out = step(ids, req)
        logits[-1].append(out.cpu())
        return out

    a = (tokens(17), 6, 32, None)
    b = (tokens(33).flip(1), 3, 55, 0)
    with patch.object(engine, "_step", record):
        for ids, budget, cap, eos in (a, b, a):
            result = engine.generate(ids, max_new_tokens=budget, capacity=cap, eos_token_id=eos)
            rows.append(dict(result=asdict(result), capacity=cap, budget=budget, eos=eos,
                             pointers=pointers(held[-1])))
    assert rows[0]["result"] == rows[2]["result"]
    assert torch.equal(torch.stack(logits[0]), torch.stack(logits[2]))
    assert len({ptr for req in held for ptr in pointers(req)}) == 6
    assert all(r.status is RequestStatus.FINISHED for r in held)
    assert model.io.embedding.weight is model.io.lm_head.weight
    for x, old in zip([*model.parameters(), *model.buffers()], before, strict=True):
        assert torch.equal(x, old)

    left, right = request(), request()
    assert len(set(pointers(left) + pointers(right))) == 4
    stale, foreign = left.begin_append(1), right.begin_append(1)
    left.abort(stale)
    active = left.begin_append(1)
    for req, ctx in ((left, stale), (left, foreign), (right, active)):
        with reject(RuntimeError):
            req.borrow_workspace(ctx)
        with reject(RuntimeError):
            req.abort(ctx)
    assert left.borrow_workspace(active) is left._workspace
    assert right.borrow_workspace(foreign) is right._workspace
    left.abort(active)
    left.finish()
    right.fail()
    terminal(left, RequestStatus.FINISHED, active)
    terminal(right, RequestStatus.FAILED, foreign)
    return dict(sequence=rows, same_id_live=[pointers(left), pointers(right)],
                unchanged_parameters_and_buffers=len(params), repeated_logits_exact=True)


def preflight(model, rows):
    engine = InferenceEngine(model)
    for p, g, cap, eos in ((2048, 2, None, None), (2048, 2, None, 0), (2046, 3, 2047, None),
                           (2047, 2, 2049, None), (2049, 1, None, None), (1, 2, 0, None)):
        prompt = tokens(p)
        with patch.object(torch, "empty", wraps=torch.empty) as alloc, \
                patch("integrations.inference.engine.RequestState") as create, reject(ValueError) as err:
            engine.generate(prompt, max_new_tokens=g, capacity=cap, eos_token_id=eos)
        alloc.assert_not_called()
        create.assert_not_called()
        assert engine._active is None and not engine._busy.locked()
        rows.append(dict(prompt=p, budget=g, capacity=cap, eos=eos, reason=str(err.exception),
                         allocations=0, requests=0))

    ids = tokens(7)
    allocate = torch.empty
    kv_shape = (CFG.num_layers, 2, 1, CFG.num_kv_heads, 6, CFG.head_dim)
    for site, target_shape in (("workspace", (SIZE,)), ("kv", kv_shape)):
        def interrupt(*shape, **kwargs):
            if shape == target_shape:
                raise MemoryError(site)
            return allocate(*shape, **kwargs)

        with patch.object(torch, "empty", interrupt), reject(MemoryError) as err:
            engine.generate(ids[:, :5], max_new_tokens=2)
        assert str(err.exception) == site and engine._active is None and not engine._busy.locked()
        assert engine.generate(ids[:, :5], max_new_tokens=2).committed_length == 6
        rows.append(dict(allocation_failure=site, recovered_engine=True))

    req = request(6)
    model.forward_cached(ids[:, :5], req)
    for site in ("config", "thread", "stream", "over_capacity"):
        if site == "config":
            target = request(config=replace(CFG, rope_theta=20000))
        else:
            target = req
        if site == "over_capacity":
            model.forward_cached(ids[:, 5:6], req)
            assert req.committed_length == 6
        old = target.committed_length
        history = target._cache._storage[..., :old, :].clone()
        error = RuntimeError if site in ("stream", "thread") else ValueError
        token = ids[:, 6:]
        with patch.object(target, "begin_append", wraps=target.begin_append) as begin, \
                patch.object(target, "write", wraps=target.write) as write, reject(error) as err:
            if site == "thread":
                with ThreadPoolExecutor(1) as pool:
                    pool.submit(model.forward_cached, token, target).result()
            elif site == "stream":
                with torch.cuda.stream(torch.cuda.default_stream()):
                    model.forward_cached(token, target)
            else:
                model.forward_cached(token, target)
        assert begin.call_count == int(site == "over_capacity")
        write.assert_not_called()
        assert target.status is RequestStatus.READY and target.active is None
        assert target.committed_length == old and torch.equal(history, target._cache._storage[..., :old, :])
        rows.append(dict(site=site, reason=str(err.exception), committed=old, status=target.status.name,
                         begin_attempts=begin.call_count, writes=write.call_count))


def recoverable(model, baseline, rows):
    ids = tokens(7)
    expected = baseline(ids[:, :6], last_token_only=True)
    middle = model.layers[1]
    for site, writes, calls in (("before_layer0", 0, 0), ("after_write1", 2, 1),
                                ("after_attention1", 2, 2), ("after_layer1", 2, 2),
                                ("before_final_norm", 4, 4), ("before_lm_head", 4, 4)):
        req = request()
        model.forward_cached(ids[:, :5], req)
        ptrs = pointers(req)
        history = req._cache._storage[..., :5, :].clone()
        version = req._workspace._version
        contexts = []

        def interrupt(*args):
            contexts.append(req.active)
            raise RecoverableHostError(site)

        write = req.write

        def after_write(ctx, index, k, v):
            write(ctx, index, k, v)
            if index == 1:
                interrupt()

        if site == "after_write1":
            hook = patch.object(req, "write", after_write)
        elif site == "after_layer1":
            hook = middle.register_forward_hook(interrupt)
        else:
            module = {"before_layer0": model.layers[0], "after_attention1": middle.attention.out_proj,
                      "before_final_norm": model.final_norm, "before_lm_head": model.io.lm_head}[site]
            hook = module.register_forward_pre_hook(interrupt)
        with hook, reject(RecoverableHostError):
            model.forward_cached(ids[:, 6:], req)
        stale, = contexts
        assert stale.written_layers == set(range(writes))
        assert req.status is RequestStatus.READY and req.active is None and req.committed_length == 5
        delta = req._workspace._version - version
        assert delta == calls and pointers(req) == ptrs
        after_abort = req._cache._storage[..., :5, :].clone()

        def check_retry(*args):
            assert req.active is not stale
            with reject(RuntimeError):
                req.borrow_workspace(stale)

        # Retry on the same stream before copying results back or waiting for completion.
        with model.layers[0].register_forward_pre_hook(check_retry):
            y = model.forward_cached(ids[:, 5:6], req)
        assert req.committed_length == 6 and pointers(req) == ptrs
        assert req._workspace._version - version == delta + CFG.num_layers
        assert torch.equal(history, after_abort)
        assert torch.equal(history, req._cache._storage[..., :5, :])
        rows.append(dict(site=site, written=sorted(stale.written_layers), version_delta=delta,
                         after_abort=stale.start, after_retry=req.committed_length, pointers=ptrs,
                         history_unchanged=True, retry=metrics(y, expected)))
        req.finish()


def unknown(model, rows):
    engine = InferenceEngine(model)
    step = engine._step
    prompt = tokens(5)
    for site, module in (("layer1", model.layers[1].attention.out_proj),
                         ("final_norm", model.final_norm), ("lm_head", model.io.lm_head),
                         ("after_commit", None)):
        seen = []

        def record(ids, req):
            seen.append(req)
            out = step(ids, req)
            if module is None and len(seen) == 2:
                raise RuntimeError(site)
            return out

        def interrupt(*args):
            if len(seen) == 2:
                raise RuntimeError(site)

        with patch.object(engine, "_step", record), reject(RuntimeError) as err:
            if module is None:
                engine.generate(prompt, max_new_tokens=4)
            else:
                with module.register_forward_pre_hook(interrupt):
                    engine.generate(prompt, max_new_tokens=4)
        assert str(err.exception) == site and len(seen) == 2 and seen[0] is seen[1]
        failed = seen[0]
        assert failed.status is RequestStatus.FAILED and failed.active is None
        assert failed.committed_length == (6 if module is None else 5)
        with reject(RuntimeError):
            failed.begin_append(1)
        assert engine._active is None and not engine._busy.locked()
        assert engine.generate(prompt, max_new_tokens=2).committed_length == 6
        rows.append(dict(site=site, calls=len(seen), status=failed.status.name,
                         committed=failed.committed_length, new_request_ok=True))


def run(report, model, baseline):
    report["isolation"] = isolation(model)
    for name, test in (("preflight", preflight), ("unknown", unknown)):
        report[name] = []
        test(model, report[name])
        print(name, report[name])
    report["recoverable"] = []
    recoverable(model, baseline, report["recoverable"])
    print("recoverable", report["recoverable"])
    prompt = tokens(5)
    with ScalarReads() as reads:
        InferenceEngine(model).generate(prompt, max_new_tokens=4)
    report["scalar_reads"] = dict(prompt=5, budget=4, count=reads.count)
