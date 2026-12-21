"""A.1 paired latency in us. Optional legacy prefill runs preserve historical bootstrap draw order."""
import statistics as s, json, csv, random
from pathlib import Path
from collections import defaultdict
med = s.median
rng = random.Random(2026)

def get(p):
    return json.load(open(p + '/results.json'))['rows']

def stats(xs, paired=False):
    q = s.quantiles(xs, n=4, method='inclusive')
    m = med(xs)
    d = dict(n=len(xs),
        median=m,
        mad=med((abs(v - m) for v in xs)), p25=q[0], p75=q[2],
        early=med(xs[:len(xs) // 2]),
        late=med(xs[len(xs) // 2:]))
    if paired:
        bs = sorted((med(rng.choices(xs, k=len(xs))) for _ in range(2000)))
        d.update(win=sum((x > 0 for x in xs)) / len(xs), lo=bs[49], hi=bs[1949])
    return d

def show(d, keys='median mad p25 p75'):
    return '/'.join((str(round(d[k], 2)) for k in keys.split()))

def run():
    rng.seed(2026)
    summary = {}
    for run in ['balanced', 'balanced2'] + [x for x in ('prefill', 'repeat') if Path(x).is_dir()]:
        data = defaultdict(dict)
        for r in get(run):
            if r['round'] < 0:
                continue
            for (k, v) in r.items():
                if k.endswith('_us'):
                    data[r['p'], r['path'], k, r['case']][r['round']] = v

        def series(p, name, key, case):
            return [data[p, name, key, case][i] for i in range(36)]
        out = summary[run] = {}
        for ((p, n, k, c), values) in data.items():
            out[f'{p}_{n}_{k}_{c}'] = stats(series(p, n, k, c))
            if c == 'B':
                for first in ['A', 'C']:
                    out[f'{p}_{n}_{k}_{first}-B'] = stats([a - b for (a, b) in zip(series(p, n, k, first), series(p, n, k, 'B'))], True)
        for (p, n) in sorted(set(((p, n) for (p, n, k, c) in data))):
            d = lambda k, c: out[f'{p}_{n}_{k}_us_{c}']
            print(run, p, n, *[show(d('api', c), 'median') for c in ['A', 'B', 'C']], show(d('forward', 'C'), 'median'), show(d('api', 'A-B'), 'median mad p25 p75 win lo hi early late'), show(d('api', 'C-B'), 'median'), *[show(d(k, c), 'median') for k in ['completed', 'event'] for c in 'ABC'])
    for ext in ['', '2']:
        data = defaultdict(dict)

        def record(key, path, value):
            if path in data[key]:
                raise ValueError(f'Duplicate observation {key} {path}')
            data[key][path] = value
        for r in csv.DictReader(open('native' + ext + '/raw.csv')):
            assert r['S'] in ('1', '32')
            record(('native', int(r['L']), ['completed_us', 'event_us', 'batch_us'][int(r['mode'])], int(r['repeat'])), 'c1' if r['S'] == '1' else 's32', float(r['us']))
        for r in get('decode' + ext):
            if r['round'] < 0:
                continue
            for k in ('api_us', 'completed_us', 'event_us'):
                if k in r:
                    record((r['level'], r['length'], 'batch_us' if r['mode'] == 'batch' else k, r['round']), r['path'], r[k])
        assert len(data) == 32 * 3 * (3 + 4 + 3), 'Incomplete native/dispatcher/model matrix'
        out = summary['decode' + ext] = {}
        for (a, l, k) in sorted(set(((a, l, k) for (a, l, k, i) in data))):
            rows = [data[a, l, k, i] for i in range(32)]
            assert all((set(row) == {'c1', 's32'} for row in rows))
            (c, b) = [stats([r[name] for r in rows]) for name in ('c1', 's32')]
            diff = stats([r['c1'] - r['s32'] for r in rows], True)
            out[f'{a}_{l}_{k}'] = dict(c1=c, s32=b, diff=diff, speedup=c['median'] / b['median'])
            print('decode' + ext, a, l, k, show(c, 'median'), show(b, 'median'), round(c['median'] / b['median'], 2), show(diff, 'median mad win lo hi'))
    for (suite, sizes) in [('overlap', (1024, 2048, 3072)), ('plateau', (512, 1024, 1536))]:
        out = summary[suite] = {}
        for n in sizes:
            rows = [r for r in get(suite) if r['round'] >= 0 and r['n'] == n]

            def values(case, key='elapsed'):
                selected = sorted(((r['round'], r[key]) for r in rows if r['case'] == case))
                assert [i for (i, _) in selected] == list(range(24))
                return [value for (_, value) in selected]
            (g, h) = map(lambda c: med(values(c)), ['g', 'h'])
            d = med(values('async', 'd'))
            ds = med(values('sync', 'd'))
            predicted = [max(g, d) + h, g + ds + h, min(g, d)]
            delta = stats([b - a for (b, a) in zip(values('sync'), values('async'), strict=True)], True)
            print(suite, n, 'async/sync us', med(values('async')), med(values('sync')))
            out[n] = dict(predicted=predicted,
                paired=delta,
                measured={c: {k: stats(values(c, k)) for k in ('elapsed', 'd', 'host', 'first')} for c in set((r['case'] for r in rows))})
    Path('stats.json').write_text(json.dumps(summary, indent=2))
