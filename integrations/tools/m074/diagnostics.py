def run():
    import json, weakref
    from contextlib import ExitStack
    from unittest.mock import patch
    import torch
    from integrations.inference.experiments.ablation import CASES, setup, call
    from integrations.inference.benchmarks.benchmark_timing import events
    from integrations.testing.inference_support import tokens

    def report(**kw):
        print(json.dumps(kw), flush=True)

    def memory(e, v, fn, stream):
        step = e._step
        refs = []
        stats = dict(buffer=0)

        def observe(ids, r):
            if not refs:
                stats['created'] = torch.cuda.memory_allocated()
                for x in (r, r._cache, r._cache._storage, r._workspace):
                    if x is not None:
                        refs.append(weakref.ref(x))
            return step(ids, r)
        with ExitStack() as s:
            s.enter_context(patch.object(e, '_step', observe))
            if v in 'CD':
                make = e._buffer

                def capture(*a):
                    stats['before_buffer'] = torch.cuda.memory_allocated()
                    buf = make(*a)
                    stats['buffer'] = buf.untyped_storage().nbytes()
                    stats['weak'] = weakref.ref(buf)
                    return buf
                s.enter_context(patch.object(e, '_buffer', capture))
            stream.synchronize()
            stats['base'] = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            fn()
            stream.synchronize()
            stats['peak'] = torch.cuda.max_memory_allocated()
            stats['after'] = torch.cuda.memory_allocated()
            if 'weak' in stats:
                refs.append(stats.pop('weak'))
            stats['alive'] = sum((r() is not None for r in refs))
            assert not stats['alive'] and stats['base'] == stats['after'], stats
            return stats
    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode(), torch.autocast('cuda', enabled=False):
        paths = setup()
        stream = torch.cuda.current_stream()
        (a, b) = events(stream)
        for (p, g) in CASES:
            ids = tokens(p)
            for (name, row) in paths.items():
                for v in 'ABCD':
                    fn = call(row[v], v, ids, g)
                    expected = fn()
                    for i in range(3):
                        report(path=name, v=v, p=p, g=g, trial=i, **memory(row[v], v, fn, stream))
                    for i in range(4):
                        stream.synchronize()
                        a.record(stream)
                        res = fn()
                        b.record(stream)
                        b.synchronize()
                        assert res == expected
                        report(path=name, v=v, p=p, g=g, trial=i, event_ms=a.elapsed_time(b))
