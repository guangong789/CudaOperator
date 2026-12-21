"""C paired request statistics in ms. Non-circular overlapping blocks of 4 and 6. P95 has only 24 samples."""

import csv, json, random, statistics as s, itertools
from .stats import indices, interaction, recovery, complete
from collections import defaultdict, Counter
from pathlib import Path
med = s.median

def q(xs, p):
    a = sorted(xs)
    t = (len(a) - 1) * p
    i = int(t)
    return a[i] + (a[min(i + 1, len(a) - 1)] - a[i]) * (t - i)

def summary(xs):
    m = med(xs)
    return dict(n=len(xs),
        median=m,
        mean=s.mean(xs),
        mad=med((abs(x - m) for x in xs)), p25=q(xs, 0.25), p75=q(xs, 0.75), p95=q(xs, 0.95),
        lo=min(xs),
        hi=max(xs))

def write(name, rows):
    with open(name + '.csv', 'w') as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)

def read(path):
    for line in open(path):
        if line.startswith('{'):
            yield json.loads(line)
rng = random.Random(20261221)

def sample(k):
    return indices(rng, 24, k, False)

def run():
    boot = {k: [sample(k) for _ in range(5000)] for k in (1, 4, 6)}

    def paired(xs):
        assert len(xs) == 24
        z = summary(xs)
        z['win'] = sum((i > 0 for i in xs)) / 24
        for (b, indices) in boot.items():
            m = sorted((med([xs[i] for i in draw]) for draw in indices))
            (z[f'b{b}_lo'], z[f'b{b}_hi']) = (q(m, 0.025), q(m, 0.975))
        return z
    absolute = []
    effects = []
    raw = []
    order = []
    env = []
    for run in ('main', 'repeat'):
        folder = Path(run)
        cfg = json.load(open(folder / 'config.json'))
        data = defaultdict(dict)
        for (i, row) in enumerate(read(folder / 'samples.jsonl')):
            (p, g, r, n, v) = [row[k] for k in ('p', 'g', 'r', 'path', 'v')]
            d = data[p, g, r]
            assert (n, v) not in d
            d[n, v] = row
        assert len(data) == 34 * len(cfg['cases'])
        names = cfg['paths']
        vs = list('ABCD') + (['control'] if run == 'main' else [])
        assert len(cfg['cases']) == (5 if run == 'main' else 2)
        assert names == (['sdpa', 'c1', 's32'] if run == 'main' else ['c1', 's32'])
        expected_cases = [(31,1),(31,16),(512,64),(31,256),(1792,256)]
        complete(map(tuple,cfg['cases']),expected_cases if run=='main' else expected_cases[-2:])
        for info in [cfg['before'], *read(folder / 'monitor.jsonl')]:
            values = info['gpu'].splitlines()[-1].split(', ')
            env.append(dict(run=run,
                utc=info['utc'],
                temp=values[3],
                sm=values[4],
                memory=values[5],
                power=values[6],
                used=values[8],
                util=values[10]))
        for (p, g) in cfg['cases']:
            base = dict(run=run, p=p, g=g)
            rounds = [data[p, g, r] for r in range(24)]
            for r in range(-10, 24):
                complete(data[p, g, r], itertools.product(names, vs))
            backend_order = [tuple(dict.fromkeys((n for (n, v) in d))) for d in rounds]
            assert len(set(backend_order)) == len(list(itertools.permutations(names)))
            assert len(set(Counter(backend_order).values())) == 1
            for name in names:
                perm = [''.join((v for (n, v) in d if n == name and v != 'control')) for d in rounds]
                assert len(set(perm)) == 24
                for v in vs:
                    for metric in ('api_ms', 'completed_ms', 'tokens_s'):
                        absolute.append(dict(**base, path=name, v=v, metric=metric, **summary([d[name, v][metric] for d in rounds])))
            for metric in ('api_ms', 'completed_ms'):
                obs = defaultdict(list)
                for (r, d) in enumerate(rounds):
                    t = {k: row[metric] for (k, row) in d.items()}

                    def add(name, values):
                        for (label, x) in values.items():
                            raw.append(dict(**base, metric=metric, r=r, path=name, effect=label, value=x))
                            obs[name, label].append(x)
                    for n in names:
                        (a, b, c, h) = [t[n, v] for v in 'ABCD']
                        I = interaction(a, b, c, h)
                        x = dict(X=a - b,
                            Y=a - c,
                            XY=a - h,
                            X_given_Y=c - h,
                            Y_given_X=b - h,
                            main_X=(a - b + c - h) / 2,
                            main_Y=(a - c + b - h) / 2,
                            I=I,
                            I_pct=100 * I / a,
                            speed_B=a / b,
                            speed_C=a / c,
                            speed_D=a / h,
                            save_pct=100 * (a - h) / a)
                        if g > 1:
                            x['I_us_decode'] = 1000 * I / (g - 1)
                        if 'control' in vs:
                            f = t[n, 'control']
                            x.update(wrapper=f - a, control_I=b + c - f - h, control_X=f - b, control_Y=f - c, control_XY=f - h)
                        add(n, x)
                    diff = {v: t['c1', v] - t['s32', v] for v in vs}
                    add('pair', dict(**diff, Recovery=recovery(diff), change_B=diff['B'] - diff['A'], change_C=diff['C'] - diff['A']))
                    order.append(dict(**base, metric=metric, r=r, order=' '.join((n + '_' + v for (n, v) in d))))
                for ((n, key), xs) in obs.items():
                    effects.append(dict(**base, metric=metric, path=n, effect=key, **paired(xs)))
    write('absolute', absolute)
    write('effects', effects)
    write('round_effects', raw)
    write('orders', order)
    write('environment', env)
    rows = list(read('diagnostics.jsonl'))
    assert len(rows) == 420
    diag = []
    for (key, gp) in itertools.groupby(rows, lambda x: (x['path'], x['p'], x['g'], x['v'])):
        (n, p, g, v) = key
        gp = list(gp)
        mem = gp[:3]
        ev = [x['event_ms'] for x in gp[3:]]
        assert [x['trial'] for x in gp] == [0, 1, 2, 0, 1, 2, 3]
        assert all((x['buffer'] == (8 * g if v in 'CD' else 0) for x in mem))
        assert len(ev) == 4 and all((x['base'] == x['after'] and (not x['alive']) for x in mem))
        diag.append(dict(path=n,
            p=p,
            g=g,
            v=v,
            created_delta=med((x['created'] - x['base'] for x in mem)),
            peak_delta=med((x['peak'] - x['base'] for x in mem)),
            buffer=mem[0]['buffer'],
            event_median=med(ev),
            event_min=min(ev),
            event_max=max(ev)))
    write('diagnostics', diag)
    checks = list(read('validate.jsonl'))
    assert checks[-1]['status'] == 'PASS'
    cases = [x for x in checks if 'full' in x]
    workloads = ((1, 1), (2048, 1), (512, 16), (31, 1), (31, 16), (512, 64), (31, 256), (1792, 256))
    complete(((x['path'], x['variant'], (x['p'], x['g'])) for x in cases), itertools.product(('sdpa', 'c1', 's32'), ('A', 'control', 'B', 'C', 'D'), workloads))
    assert len(diag) == 60 and checks[-1]['status'] == 'PASS'
    assert len(cases) == 120 and sum((x['g'] for x in cases)) == 9165
    for x in cases:
        g = x['g']
        assert x['scalar'] == dict(A=1 + 2 * g, control=1 + 2 * g, B=2 + g, C=1 + g, D=2)[x['variant']]
        assert x['final'] == int(x['variant'] in ('C', 'D'))
        assert not any((x['full'][k] for k in ('nan', 'inf', 'violations')))
        assert x['same']['max_abs'] == 0
    counts = dict((json.loads(line) for line in open('prof.jsonl')))
    for (v, n) in zip('ABCD', (33, 18, 17, 2)):
        assert counts[v]['aten::_local_scalar_dense'] == n
    print('checks', len(cases), 'logits', sum((x['g'] for x in cases)), 'memory', 3 * len(diag))
