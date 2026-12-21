"""A.1 projection timing in us. Check every kernel ordinal against the paired Kineto operator list."""
import json, statistics as s
from collections import Counter
from .trace import capture, union

def run():
    db = capture('newtarget.sqlite')
    cpu = json.load(open('timeline/trace.json'))['traceEvents']
    mapping = {}
    for tag in [x for x in cpu if x.get('cat') == 'user_annotation']:
        events = [x for x in cpu if tag['ts'] <= x.get('ts', 0) < tag['ts'] + tag['dur']]
        ids = {x['args']['External id']: x['name'] for x in events if x.get('cat') == 'cpu_op'}
        ops = [ids[x['args']['External id']] for x in events if x.get('name') == 'cudaLaunchKernel']
        key = tag['name'].split('_')[-1]
        assert mapping.setdefault(key, ops) == ops
    rows = []
    for (tag, lo, hi) in db.execute('select text,start,end from NVTX_EVENTS order by start'):
        key = tag.split('_')[-1]
        ops = mapping[key]
        kernels = list(db.execute('select k.start,k.end,s.value,r.start,r.end,k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k\n     join StringIds s on k.shortName=s.id join CUPTI_ACTIVITY_KIND_RUNTIME r using(correlationId)\n     where r.start between ? and ? order by k.start', (lo, hi)))
        copy = list(db.execute('select start,end from CUPTI_ACTIVITY_KIND_MEMCPY where start between ? and ?', (lo, hi)))
        sync = list(db.execute('select r.start,r.end from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id where r.start between ? and ? and s.value like "cudaStreamSynchronize%" order by r.start', (lo, hi)))
        assert len(ops) == len(kernels) and len(set((k[-1] for k in kernels))) == 1
        spans = [k[:2] for k in kernels]
        total = sum((y - x for (x, y) in spans)) / 1000
        active = union(spans)
        span = (spans[-1][1] - spans[0][0]) / 1000
        groups = Counter()
        after = []
        attention = 0
        labels = ['norm'] * 6 + ['qkv'] + ['rope'] * 14 + ['kv_write'] * 2 + ['attention'] * (1 if key == 'c1' else 2) + ['out', 'residual'] + ['norm'] * 6 + ['ffn'] * 4 + ['residual']
        labels = ['input'] * 4 + labels * 4 + ['norm'] * 6 + ['head']
        assert len(labels) == len(ops)
        for (i, (x, y, name, u, v, stream)) in enumerate(kernels):
            assert (name in ['decode', 'merge_attention', 'partial_attention']) == (labels[i] == 'attention') == ops[i].startswith('cudaoperator')
            assert (name in ['gemv2T_kernel_val', 'kernel']) == (ops[i] == 'aten::mm')
            assert (labels[i] == 'kv_write') == (ops[i] == 'aten::copy_')
            groups[labels[i]] += (y - x) / 1000
            if name in ['decode', 'merge_attention', 'partial_attention']:
                groups[name] += (y - x) / 1000
            if name in ['decode', 'merge_attention']:
                nxt = kernels[i + 1]
                after.append(dict(launch_start=(nxt[3] - y) / 1000, launch_end=(nxt[4] - y) / 1000, gap=(nxt[0] - y) / 1000))
        launch_overlap = union([(max(x, u), min(y, v)) for (x, y) in spans for (_, _, _, u, v, _) in kernels if max(x, u) < min(y, v)])
        r = dict(tag=tag,
            count=len(spans),
            span=span,
            kernel_sum=total,
            active=active,
            other=total - groups['attention'],
            gap=span - active,
            copy=union(copy),
            stream_uncovered=span - union(spans + copy),
            launch_overlap=launch_overlap,
            host_sync=[(y - x) / 1000 for (x, y) in sync],
            after=after,
            groups=groups,
            post_end=sum((kernels[i + 1][3] > k[1] for (i, k) in enumerate(kernels[:-1]))))
        print(tag, len(spans), *[round(r[k], 2) for k in ['span', 'active', 'other', 'gap', 'copy', 'launch_overlap', 'post_end']], r['host_sync'], round(groups['attention'], 2))
        rows.append(r)
    assert sum((x['count'] for x in rows)) == db.execute('select count(*) from CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0]
    assert len(rows) == 8 and set(mapping) == {'c1', 's32'}
    for key in mapping:
        rr = [r for r in rows if r['tag'].endswith(key)]
        a = [a for r in rr for a in r['after']]
        print(key, {k: round(s.median((t[k] for t in a)), 2) for k in a[0]}, sum((t['launch_end'] < 0 for t in a)), sum((t['launch_start'] > 0 for t in a)))
        print({k: round(s.median((t['groups'][k] for t in rr)), 2) for k in rr[0]['groups']})
        print({k: round(s.median((t[k] for t in rr)), 2) for k in ['span', 'active', 'other', 'gap', 'copy', 'launch_overlap', 'post_end']})
    json.dump(dict(ns=rows, kineto_ordinal=mapping), open('trace_stats.json', 'w'), indent=2)
