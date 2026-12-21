"""Continuous decode, first decode kernel to final argmax. All durations in us per decode unless marked totals."""
import statistics as s, csv, json
from .trace import capture, union as duration, outstanding as pending_count

def write(file, rows):
    with open(file, 'w') as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)

def med(ns):
    return s.median(ns) / 1000.0 if ns else None

def run():
    db = capture('trace.sqlite')
    rows = []
    segments = []
    plot = {}
    for (tag, lo, hi) in db.execute("select text,start,end from NVTX_EVENTS where text like 'run_%' order by start"):
        (_, name, v) = tag.split('_')
        steps = list(db.execute("select start,end from NVTX_EVENTS where text like 'step_%' and start between ? and ? order by start", (lo, hi)))
        if name not in ('c1', 's32', 'sdpa') or v not in tuple('ABCD'):
            raise ValueError(f'Unexpected range {tag}')
        assert len(steps) == 16 and steps[-1][1] <= hi
        args = (lo, hi)
        k = list(db.execute('select k.start,k.end,s.value,r.start,r.end,k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k\n            join StringIds s on k.shortName=s.id join CUPTI_ACTIVITY_KIND_RUNTIME r using(correlationId)\n            where r.start between ? and ? order by k.start', args))
        copies = list(db.execute('select m.start,m.end,m.copyKind,m.bytes,r.start,r.end from CUPTI_ACTIVITY_KIND_MEMCPY m\n            join CUPTI_ACTIVITY_KIND_RUNTIME r using(correlationId) where r.start between ? and ? order by r.start', args))
        sync = list(db.execute("select r.start,r.end from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId\n            where r.start between ? and ? and s.value like 'cudaStreamSynchronize%' order by r.start", args))
        assert len({i[-1] for i in k}) == 1
        assert len(sync) == sum((t == 2 for (_, _, t, *_) in copies)) == dict(A=33, B=18, C=18, D=3)[v]
        saves = [x for x in copies if x[2:4] == (8, 8)]
        assert len(saves) == 16 * int(v in 'CD')
        units = [[x for x in k if a <= x[3] < (steps[i + 1][0] if i < 15 else hi)] for (i, (a, b)) in enumerate(steps)]
        assert all((sum((x[3] >= b for x in u)) == 1 for ((_, b), u) in zip(steps, units)))
        att = lambda n: n in ('partial_attention', 'merge_attention', 'decode', 'flash_attention_cached') or n.startswith('fmha_')
        ks = sum(units[1:], [])
        active = duration([x[:2] for x in ks])
        span = (ks[-1][1] - ks[0][0]) / 1000
        attention = [x for x in ks if att(x[2])]
        proj = []
        trans = []
        for i in range(1, 16):
            u = units[i]
            for (j, x) in enumerate(u):
                if att(x[2]) and x[2] != 'partial_attention':
                    y = u[j + 1]
                    assert y[2] in ('kernel', 'gemv2T_kernel_val'), y
                    proj.append((y[3] - x[1], y[4] - x[1], y[0] - x[1]))
            prev = units[i - 1][-1]
            embed = next((x for x in u if 'indexSelect' in x[2]))
            seg = dict(path=name,
                v=v,
                i=i,
                first_launch_end_vs_prev_argmax_us=(u[0][4] - prev[1]) / 1000,
                embed_submit_vs_prev_argmax_us=(embed[4] - prev[1]) / 1000,
                first_launch_end_vs_prev_logits_us=(u[0][4] - units[i - 1][-2][1]) / 1000,
                argmax_next_gap_us=(u[0][0] - prev[1]) / 1000,
                forward_gap_us=(u[0][0] - units[i - 1][-2][1]) / 1000,
                host_step_gap_us=(steps[i][0] - steps[i - 1][1]) / 1000,
                outstanding_at_first_api_end=sum((x[1] > u[0][4] for x in units[i - 1])))
            segments.append(seg)
            if i > 1:
                trans.append(seg)
        assert len(proj) == 60
        busy = [x[:2] for x in ks]
        launch = [x[3:5] for x in ks]
        overlap = active + duration(launch) - duration(busy + launch)
        ends = sorted((x[1] for x in k))
        outstanding = [pending_count(ends, j, x[4]) for (j, x) in enumerate(k) if x[3] >= steps[1][0]]
        expected = {'c1': ['decode'], 's32': ['partial_attention', 'merge_attention'], 'sdpa': ['fmha_cutlassF_f32_aligned_64x64_rf_sm80']}[name]
        for u in units[1:]:
            if [x[2] for x in u if att(x[2])] != expected * 4:
                raise ValueError(f'Unexpected attention kernels in {tag}')
        assert len(attention) == (120 if name == 's32' else 60)
        assert all((a[4] <= b[4] for (a, b) in zip(k, k[1:]))), 'Non-serial launches'
        att_us = duration([x[:2] for x in attention])
        gap = span - active
        rows.append(dict(path=name,
            v=v,
            kernels=len(k),
            att_total=sum((att(x[2]) for x in k)),
            sync=len(sync),
            sync_us=duration(sync), d2h=sum((x[2] == 2 for x in copies)),
            saved=len(saves),
            save_gpu_us=duration([x[:2] for x in saves]),
            save_host_us=duration([x[4:] for x in saves]),
            decode_k=len(ks),
            att_k=len(attention),
            att_us=att_us / 15,
            other_us=(active - att_us) / 15,
            active_us=active / 15,
            span_us=span / 15,
            gap_us=gap / 15,
            ratio=active / span,
            launch_overlap_us=overlap / 15,
            launch_api_us=duration(launch) / 15,
            proj_after=sum((t > 0 for (t, _, _) in proj)),
            proj_start_us=med([x[0] for x in proj]),
            proj_gap_us=med([x[2] for x in proj]),
            q_median=s.median(outstanding),
            q_max=max(outstanding),
            first_early=sum((x['first_launch_end_vs_prev_argmax_us'] < 0 for x in trans)),
            embed_early=sum((x['embed_submit_vs_prev_argmax_us'] < 0 for x in trans)),
            before_logits=sum((x['first_launch_end_vs_prev_logits_us'] < 0 for x in trans)),
            inter_gap_us=s.median((x['argmax_next_gap_us'] for x in trans)),
            inter_submit_us=s.median((x['first_launch_end_vs_prev_argmax_us'] for x in trans)),
            inter_forward_us=s.median((x['forward_gap_us'] for x in trans)),
            prefill_early=segments[-15]['embed_submit_vs_prev_argmax_us']))
        plot[tag] = dict(k=[[a, b, int(att(n)), c, d] for (a, b, n, c, d, _) in k], steps=steps, sync=sync, copies=copies)
    assert len(rows) == 12 and len(plot) == 12
    assert sum((x['kernels'] for x in rows)) == db.execute('select count(*) from CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0]
    write('runtime.csv', rows)
    write('transitions.csv', segments)
    json.dump(plot, open('intervals.json', 'w'))
    for x in rows:
        print(*[round(y, 2) if type(y) == float else y for y in x.values()])
