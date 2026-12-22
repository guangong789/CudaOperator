"""D1.3. Run as a module. Set TORCH_LOGS=aot_graphs,output_code,recompiles for compiler logs."""
import argparse
import importlib
import json
import traceback
from datetime import datetime, timezone

import torch

from ...testing.numerical import SEED, metrics
from ..load_extension import BUILD, load_extension
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from ...testing import cached_fixtures as val
from ...testing.tensor_metadata import abstract_metadata as metadata, storage

ops = torch.ops.cudaoperator
L, H, P = 33, 4, 2048
SIZE = H * 32 * 66


def args_for(name):
    xs = val.inputs(H, L if name == 'cached_prefill' else 1, L, P)
    if name == 'split_kv_decode':
        return (*xs, val.scratch(H)[1], L, 8)
    return (*xs, L)


def fake_checks():
    from .. import fake_registration
    importlib.reload(fake_registration)
    results = {}
    mode = FakeTensorMode(allow_fallback_kernels=False)
    for name in val.NAMES:
        op = getattr(ops, name)
        args = args_for(name)
        expected = metadata(op(*args))
        with mode:
            xs = tuple(mode.from_tensor(x) if torch.is_tensor(x) else x for x in args)
            y = op(*xs)
            assert isinstance(y, FakeTensor)
            assert not any(torch._C._is_alias_of(y, x) for x in xs if torch.is_tensor(x))
            actual = metadata(y)
            assert dict(actual, type='Tensor') == expected and y.layout == torch.strided
            results[name] = dict(inputs=[metadata(x) for x in xs if torch.is_tensor(x)],
                                 fake=actual, eager=expected)
    with mode:
        q, k, v, w, length, s = xs
        invalid = {
            'dtype': (0, q.double()), 'rank': (0, q[0]), 'D': (0, q[..., :32].contiguous()),
            'batch': (0, q.expand(2, -1, -1, -1).contiguous()), 'device': (0, q.cpu()),
            'heads': (0, q[:, :2]), 'grad': (0, q.detach().requires_grad_()),
            'capacity': (2, v[:, :, :32].contiguous()), 'layout': (1, k.transpose(1, 2)),
            'T': (0, q.repeat(1, 1, 2, 1)), 'length': (4, P+1), 'zero': (4, 0),
            'short': (3, w[:H*s*66-1]), 'stride': (3, w[::2]), 'rank_ws': (3, w[None]),
            'low': (5, 1), 'high': (5, 33)}
        results['rejected'] = {}
        for key, (i, value) in invalid.items():
            bad = list(xs)
            bad[i] = value
            try:
                ops.split_kv_decode(*bad)
            except RuntimeError as exc:
                results['rejected'][key] = str(exc).splitlines()[0]
            else:
                raise AssertionError(key)
    return results


def opcheck(name, check):
    args = args_for(name)
    # Independent contiguous leaves per check. Shared layer views are covered separately.
    args = tuple(x.clone(memory_format=torch.contiguous_format) if torch.is_tensor(x) else x
                 for x in args)
    return torch.library.opcheck(getattr(ops, name).default, args, test_utils=(check,))


def prefill(q, k, v):
    return ops.cached_prefill(q, k, v, L)


def decode(q, k, v):
    return ops.cached_decode(q, k, v, L)


def single(q, k, v, w):
    return ops.split_kv_decode(q, k, v, w, L, 32)


def observe(q, k, v, w):
    y = ops.split_kv_decode(q, k, v, w, L, 8)
    return y, w[:64].clone()


def twice(q, k, v, q2, k2, v2, w):
    a = ops.split_kv_decode(q, k, v, w, L, 8)
    b = ops.split_kv_decode(q2, k2, v2, w, L, 8)
    return a, b


def partial(q, k, v, w):
    return ops.split_kv_decode(q, k, v, w, L, 2)


CASES = {'prefill': (prefill, 0), 'decode': (decode, 0), 'A': (single, 32),
         'B': (observe, 8), 'C': (twice, 8), 'D': (partial, 2)}


def profile_call(fn, args):
    # Separate diagnostic call. Kineto records Storage addresses at the dispatcher boundary.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                record_shapes=True, profile_memory=True) as p:
        fn(*args)
    events = []

    def walk(event):
        fields = event.extra_fields
        if hasattr(fields, 'inputs'):
            events.append(dict(op=event.name, inputs=[
                (x.storage_data_ptr, x.sizes) if hasattr(x, 'storage_data_ptr') else None
                for x in fields.inputs]))
        elif hasattr(fields, 'alloc_size'):
            events.append(dict(bytes=fields.alloc_size, ptr=fields.ptr))
        for child in event.children:
            walk(child)

    for root in p.profiler.kineto_results.experimental_event_tree():
        walk(root)
    return events


def fixed(case, backend, folder):
    torch._dynamo.reset()
    torch.manual_seed(SEED)
    fn, s = CASES[case]
    groups = [val.inputs(H, L if case == 'prefill' else 1, L, P)
              for _ in range(2 if case == 'C' else 1)]
    xs = sum(groups, ())
    w = torch.full((SIZE,), val.SENTINEL, device='cuda')
    args = (*xs, w) if s else xs
    graphs = []

    def inspect(gm, _):
        graphs.append(gm.code)
        assert gm.code.count('torch.ops.cudaoperator.') == len(groups)
        return gm.forward

    run = fn if backend == 'direct' else torch.compile(
        fn, backend=inspect if backend == 'inspect' else backend, fullgraph=True, dynamic=False)
    rows = []
    snapshot = None
    observations = []
    for phase in ('first', 'warmup', 'steady1', 'steady2', 'steady3'):
        # Change input values without resetting the workspace.
        for q, k, v in groups:
            q.normal_()
        refs = [val.reference(*g, L, case == 'prefill') for g in groups]
        before = w.clone()
        expected = before.clone()
        if s:
            fn(*xs, expected)
        saved = [x.clone() for x in xs]
        versions = [x._version for x in args]
        out = run(*args)
        after = [x._version for x in args]
        ys = out if isinstance(out, tuple) else (out,)
        assert len(ys) == len(groups) + int(case == 'B')
        assert all(torch.equal(x, old) for x, old in zip(xs, saved))
        assert versions[:len(xs)] == after[:len(xs)]
        checks = []
        for (q, _, _), y, ref in zip(groups, ys, refs):
            val.check_output(y, q, *args)
            assert y.stride() == torch.empty_like(q, memory_format=torch.contiguous_format).stride()
            checks.append(metrics(y, ref))
            assert checks[-1]['status'] == 'PASS', checks[-1]
        if s:
            assert torch.equal(w, expected) and not torch.equal(before, w)
            assert torch.equal(before[H*s*66:], w[H*s*66:])
            if case == 'B':
                assert torch.equal(ys[1], expected[:64])
                observations.append(dict(phase=phase, workspace=storage(w),
                                         snapshot=storage(ys[1]),
                                         aliases=torch._C._is_alias_of(ys[1], w),
                                         prior_changed=snapshot is not None and
                                         not torch.equal(snapshot[0], snapshot[1])))
                snapshot = (ys[1], ys[1].clone())
        rows.append(dict(phase=phase, before=versions, after=after, checks=checks,
                         changed=int((before != w).sum()), tail_changed=int((before[H*s*66:] != w[H*s*66:]).sum())))
    if graphs:
        (folder / (case + '.fx')).write_text('\n'.join(graphs))
    result = dict(rows=rows, storages=[storage(x) for x in args])
    if observations:
        result['snapshots'] = observations
        result['independent'] = not any(x['aliases'] or x['prior_changed'] for x in observations)
    if backend != 'inspect':
        try:
            result['events'] = profile_call(run, args)
        except Exception:
            result['profile_error'] = traceback.format_exc()
    return result


def varying(dynamic):
    torch._dynamo.reset()
    graphs, rows = [], []

    def inspect(gm, _):
        graphs.append(gm.code)
        return gm.forward

    def f(q, k, v, w, length, splits):
        return ops.split_kv_decode(q, k, v, w, length, splits)

    run = torch.compile(f, backend=inspect, fullgraph=True, dynamic=dynamic)
    w = torch.full((SIZE,), val.SENTINEL, device='cuda')
    for length, s, capacity in ((33, 8, P), (34, 8, P), (34, 2, P), (34, 2, 512), (33, 8, P)):
        xs = val.inputs(H, 1, length, capacity)
        y = run(*xs, w, length, s)
        check = metrics(y, val.reference(*xs, length, False))
        assert check['status'] == 'PASS'
        rows.append((length, s, capacity, len(graphs), check['max_abs']))
    return dict(graphs=graphs, rows=rows)


def main():
    load_extension()
    if not __debug__:
        raise RuntimeError('Assertions required')
    folder = BUILD / 'cached_compiler' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder.mkdir(parents=True)
    print(folder)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    data = dict(torch=torch.__version__, seed=SEED, gpu=torch.cuda.get_device_name())
    failed = []

    def record(label, fn, *args):
        print('BEGIN', label, flush=True)
        try:
            data[label] = fn(*args)
            if data[label].get('independent') is False:
                failed.append(label + ': snapshot alias')
                print('FAIL', label, data[label]['snapshots'])
                return
            print('PASS', label)
        except Exception:
            data[label] = dict(error=traceback.format_exc())
            failed.append(label)
            print('FAIL', label, data[label]['error'])
        finally:
            (folder / 'results.json').write_text(json.dumps(data, indent=2, allow_nan=False))

    record('fake', fake_checks)
    for name in val.NAMES:
        for test in ('test_schema', 'test_autograd_registration', 'test_faketensor', 'test_aot_dispatch_dynamic'):
            record(name + '.' + test, opcheck, name, test)
    with torch.no_grad(), torch.autocast('cuda', enabled=False):
        for backend in ('direct', 'inspect', 'eager', 'aot_eager', 'inductor'):
            with torch._inductor.config.patch({'trace.enabled': True, 'trace.debug_dir': str(folder / 'debug')}):
                for case in CASES:
                    record(backend + '.' + case, fixed, case, backend, folder)
        for dynamic in (False, True):
            record('varying.' + str(dynamic), varying, dynamic)
    if failed:
        raise SystemExit(str(failed))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
