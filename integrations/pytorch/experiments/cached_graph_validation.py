"""Raw eager CUDA Graph capture, changing data at fixed addresses. No compiler."""
import argparse
import json
import traceback
from datetime import datetime, timezone

import torch

from ...testing.numerical import SEED, metrics
from ..load_extension import BUILD, load_extension

from ...testing import cached_fixtures as val


def experiment(name, rows):
    length, capacity, heads, splits = 33, 2048, 4, 8
    prefill = name == 'cached_prefill'
    split = name == 'split_kv_decode'
    op = getattr(torch.ops.cudaoperator, name)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        xs = val.inputs(heads, length if prefill else 1, length, capacity)
        w = torch.full((heads*32*66,), val.SENTINEL, device='cuda') if split else None
        used = heads*splits*66
        args = (*xs, w, length, splits) if split else (*xs, length)
        tensors = (*xs, w) if split else xs
        pointers = [x.data_ptr() for x in tensors]

        def snapshot(stage, old=None):
            stream.synchronize()
            assert pointers == [x.data_ptr() for x in tensors]
            row = dict(stage=stage, ptr=pointers, versions=[x._version for x in tensors])
            if split:
                row.update(first=w[:4].tolist(), tail_changed=int((w[used:] != val.SENTINEL).sum()))
                if old is not None:
                    row['changed'] = int((w[:used] != old[:used]).sum())
                assert not row['tail_changed']
            rows.append(row)
            return row

        snapshot('initial')
        for _ in range(3):
            op(*args)
        snapshot('warm')
        # Change data before capture so accidental execution is observable.
        for x in xs:
            x.normal_()
        previous = w.clone() if split else None
        snapshot('before')
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = op(*args)
        row = snapshot('captured', previous)
        if split:
            assert not row['changed']
        # No reads of y until the graph has actually executed.
        last = None
        for i in range(1, 11):
            for x in xs:
                x.copy_(torch.randn_like(x))
            versions = [x._version for x in xs]
            saved = [x.clone() for x in xs]
            graph.replay()
            row = snapshot(i, previous)
            assert versions == row['versions'][:3]
            assert all(torch.equal(x, z) for x, z in zip(xs, saved))
            row['output'] = y.data_ptr()
            row['sample'] = y.flatten()[:4].tolist()
            row['check'] = metrics(y, val.reference(*xs, length, prefill))
            assert row['check']['status'] == 'PASS'
            assert last is None or not torch.equal(last, y)
            last = y.clone()
            if split:
                assert row['changed']
                # Separate scratch for comparison. Never reset the captured workspace.
                reference_ws = torch.full_like(w, val.SENTINEL)
                op(*xs, reference_ws, length, splits)
                assert torch.equal(w, reference_ws)
                previous = w.clone()
        stream.synchronize()


@torch.no_grad()
def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    load_extension()
    folder = BUILD / 'cached_graph' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder.mkdir(parents=True)
    print(folder)
    results = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), seed=SEED)
    failed = []
    for name in val.NAMES:
        rows = results[name] = []
        try:
            experiment(name, rows)
            print(name, 'PASS', max(r['check']['max_abs'] for r in rows if 'check' in r))
        except Exception:
            failed.append(name)
            rows.append(dict(error=traceback.format_exc()))
            print(name, rows[-1]['error'])
        (folder / 'results.json').write_text(json.dumps(results, indent=2, allow_nan=False))
    if failed:
        raise SystemExit(str(failed))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
