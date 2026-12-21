"""Compact cross-process and cross-layer tables. Never concatenate independent samples."""
from .matrix import ROOT, SPECIAL, PATHS, save, read
import csv
from statistics import median as med

def load(stage, name):
    with (ROOT / stage / (name + '.csv')).open() as f:
        for r in csv.DictReader(f):
            for (k, v) in r.items():
                if k in ('level', 'mode', 'metric', 'stage', 'path', 'left', 'right'):
                    continue
                r[k] = int(v) if k in ('p', 'g', 'l', 'n') else float(v)
            yield r

def group(r):
    return tuple((r[k] for k in ('level', 'p', 'g', 'l', 'mode', 'metric')))

def run():
    allrows = []
    for stage in ['before', 'full', 'repeat', 'after']:
        stats = {(group(r), r['path']): r for r in load(stage, 'summary')}
        contrasts = {(group(r), r['left'], r['right']): r for r in load(stage, 'paired')}
        for ((key, a, b), d) in contrasts.items():
            if a != 'c1':
                continue
            (level, p, g, l, mode, metric) = key
            row = dict(stage=stage, level=level, p=p, g=g, l=l, mode=mode, metric=metric, n=d['n'])
            for name in PATHS:
                if (key, name) in stats:
                    entry = stats[key, name]
                    row[name] = entry['median']
                    row[name + '_mad'] = entry['mad']
                    row[name + '_p95'] = entry['p95']
            for (left, right) in [('c1', 's32'), ('sdpa', 'c1'), ('sdpa', 's32')]:
                if (key, left, right) not in contrasts:
                    continue
                q = contrasts[key, left, right]
                for k in ['median', 'mad', 'low', 'high', 'block_low', 'block_high', 'win_right', 'ratio_medians', 'median_ratio', 'early', 'late']:
                    row[left + '_' + right + '_' + k] = q[k]
            allrows.append(row)
    save('overview.csv', allrows)
    save('primary.csv', (r for r in allrows if r['mode'] == 'wall' and r['metric'] == ('api_ms' if r['level'] == 'engine' else 'completed_ms')))
    save('logical.csv', (dict(request=name, P=p, G=g, final_l=p + g - 1, mean_l=p + g / 2 if g > 1 else None, bytes=8192 * (g - 1) * (2 * p + g) // 2, mib=(g - 1) * (p + g / 2) / 128) for ((p, g), name) in SPECIAL.items()))
    env = []
    for stage in ['before/dispatcher', 'full', 'repeat', 'after/dispatcher']:
        r = read(ROOT / stage / 'report.json')
        for s in [r['start'], *r.get('snapshots', []), r['end']]:
            a = next(csv.reader([s['gpu'].splitlines()[1]], skipinitialspace=True))
            env.append(dict(stage=stage, utc=s['utc'], block=s.get('block'), gpu=a[1], driver=a[2], temp_c=a[3], clock_sm=a[4], clock_memory=a[5], power=a[6], used=a[8], util=a[10]))
    save('environment.csv', env)
