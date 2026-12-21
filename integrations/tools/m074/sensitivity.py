"""Resample the same six-round temporal blocks across lengths. Five blocks only."""
from .matrix import ROOT, PATHS, SEED, med, mean, save, defaultdict, json, random
def slope(xs,ys):
    xm=mean(xs)
    return sum((x-xm)*y for x,y in zip(xs,ys))/sum((x-xm)**2 for x in xs)
def collect(stage):
    data=defaultdict(lambda: defaultdict(list))
    for line in (ROOT/stage/'samples.jsonl').open():
        t=json.loads(line)
        if t['mode']!='wall' or t['iteration']<0:continue
        if t['level']=='decode':
            data[t['path'],t['kv_len']][t['block']].append(t['values']['completed_ms'])
    return data
def estimate_stage(stage):
    data=collect(stage)
    xs=sorted({x for _,x in data})
    rng=random.Random(SEED)
    picks=[rng.choices(range(5),k=5) for i in range(2000)]
    for path in PATHS:
        def estimate(index):
            return 1000*slope(xs,[med([v for i in index for v in data[path,x][i]]) for x in xs])
        bs=sorted(estimate(idx) for idx in picks)
        yield dict(stage=stage,path=path,points=len(xs),us_per_token=estimate(range(5)),low=bs[49],high=bs[1949],
                   **{f'block_{i}':estimate([i]) for i in range(5)})


def run():
    save('slope_sensitivity.csv',list(estimate_stage('full'))+list(estimate_stage('repeat')))
    crossings()


def crossings():
    """Exploratory linear intersection. Keep out-of-domain and ill-conditioned fits visible."""
    rows=[]
    for stage in ('full','repeat'):
        data=collect(stage)
        lengths=sorted({x for _,x in data})
        for block in [None,*range(5)]:
            def point(name,x):
                groups=data[name,x]
                return med(groups[block] if block is not None else [v for group in groups.values() for v in group])
            gaps=[point('c1',x)-point('s32',x) for x in lengths]
            delta=slope(lengths,gaps)
            root=mean(lengths)-mean(gaps)/delta if abs(delta)>1e-12 else None
            rows.append(dict(stage=stage,block='all' if block is None else block,
                             slope_ms_per_token=delta,linear_intersection=root,
                             min_length=min(lengths),max_length=max(lengths),
                             in_range=root is not None and min(lengths)<=root<=max(lengths)))
    save('crossings.csv',rows)
