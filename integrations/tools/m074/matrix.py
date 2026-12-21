"""Offline audit, paired statistics and fits. Times in ms, including operator data."""
import csv
from collections import Counter, defaultdict
from itertools import permutations
import json
from math import sqrt
from pathlib import Path
import random
from statistics import median as med, mean, quantiles
from functools import lru_cache
from .stats import indices as draw, complete

ROOT = Path('.')
PATHS = ('sdpa','c1','s32')
SPECIAL = {(2048,1):'A',(31,256):'B',(1792,256):'C'}
SEED = 2026


def read(p):
    return json.loads(p.read_text())


def save(name, rows):
    rows = list(rows)
    if not rows:
        return
    with (ROOT/name).open('w', newline='') as f:
        out = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        out.writeheader()
        out.writerows(rows)


def summary(xs):
    m = med(xs)
    q = quantiles(xs, n=100, method='inclusive')
    return dict(n=len(xs), median=m, mean=mean(xs), mad=med(abs(x-m) for x in xs),
                p25=q[24], p75=q[74], p95=q[94], min=min(xs), max=max(xs))


@lru_cache(None)
def resamples(n, size):
    # Paired percentile bootstrap and circular moving-block sensitivity.
    rng = random.Random(SEED + n + size)
    def indices():
        return draw(rng,n,size,True)
    return [indices() for _ in range(2000)]


def ci(xs, size=1):
    samples = sorted(med([xs[i] for i in idx]) for idx in resamples(len(xs), size))
    return samples[49], samples[1949]


def paired(left, right):
    ds = [x-y for x,y in zip(left,right,strict=True)]
    speeds = [x/y for x,y in zip(left,right,strict=True)]
    half = len(ds)//2
    lo, hi = ci(ds)
    blo, bhi = ci(ds, 6)
    slo, shi = ci(speeds)
    return dict(**summary(ds), win_right=mean(d>0 for d in ds), ties=ds.count(0),
                ratio_medians=med(left)/med(right), median_ratio=med(speeds),
                ratio_low=slo,ratio_high=shi,low=lo,high=hi,block_low=blo,block_high=bhi,
                early=med(ds[:half]),late=med(ds[half:]))


def audit(folder):
    errors, calls, count = [], Counter(), 0
    cases = {}
    for line in (folder/'preflight.jsonl').open():
        r = json.loads(line)
        p,g = r['prompt'],r['budget']
        key = (r['level'],p,g)
        assert key not in cases
        cases[key] = r
        if g:
            count += g
            assert len({tuple(c['generated']['generated_token_ids']) for c in r['checks'].values()})==1
        for name,c in r['checks'].items():
            assert not c['sdpa_ops'] if name!='sdpa' else not c['calls']
            calls.update(x['op'] for x in c['calls'])
            errors.extend(c['errors'])
    assert not any(e['nan'] or e['inf'] or e['violations'] for e in errors)
    return dict(stage=folder.name,cases=len(cases),generated_per_backend=count,logits=len(errors),
                max_abs=max(e['max_abs'] for e in errors),**calls)


def observations(folder):
    order = defaultdict(list)
    last = 0
    data = defaultdict(dict)
    pooled = defaultdict(list)
    quarters = []
    checkpoints = defaultdict(dict)
    with (folder/'samples.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            assert r['end_ns'] > last
            last = r['end_ns']
            i = r['iteration']
            p,g,l = r['prompt'],r['budget'],r['kv_len']
            level, name, mode = r['level'],r['path'],r['mode']
            assert l == (p+1 if level=='decode' else p+max(0,g-1))
            key = level,p,g,l,mode
            order[key,i].append(name)
            if i < 0:
                continue
            values = r['values']
            required = {'event_ms'} if mode=='event' else {'completed_ms','api_ms'}
            if not required <= values.keys():
                raise ValueError(f'Missing metric for {key}')
            if mode=='tokens':
                itl = r['itl_ms']
                assert len(itl)==g-1 and len(r['ready_ns_from_start'])==g
                assert abs(values['api_ms']-values['ttft_ms']-sum(itl)-values['finish_ms']) < 1e-6
                if itl:
                    assert abs(values['tpot_ms']-mean(itl)) < 1e-6
                    pooled[key,name].extend(itl)
                    values['request_itl_p95_ms'] = summary(itl)['p95']
                else:
                    assert 'tpot_ms' not in values
                if g==256:
                    bins = [itl[j*len(itl)//4:(j+1)*len(itl)//4] for j in range(4)]
                    for j,xs in enumerate(bins):
                        quarters.append(dict(request=SPECIAL[p,g],path=name,iteration=i,quarter=j+1,
                                             first_l=p+1+j*len(itl)//4,last_l=p+(j+1)*len(itl)//4,
                                             **summary(xs)))
                    checkpoints[p,name][i] = (med(bins[0]),med(bins[-1]))
            for k,x in values.items():
                d = data[key+(k,),name]
                assert i not in d
                d[i] = x
    observed = Counter(row['level'] for row in
                       map(json.loads,(folder/'samples.jsonl').read_text().splitlines())
                       if row['iteration']>=0 and row['mode']=='wall')
    expected = (810,900,1890) if folder.name=='full' else (180,270,270)
    assert tuple(observed[key] for key in ('prefill','decode','engine'))==expected, observed
    print('wall samples',sum(observed.values()),'ITL',sum(map(len,pooled.values())))
    expected_cases = {(x['level'],x['prompt'],x['budget']) for x in
                      map(json.loads,(folder/'preflight.jsonl').read_text().splitlines())}
    groups = {k for k,i in order}
    complete({k[:3] for k in groups}, expected_cases)
    for level,p,g in expected_cases:
        modes = {'wall'} if folder.name=='repeat' else {'wall','event'}
        if g:
            modes.add('tokens')
        complete({k[-1] for k in groups if k[:3]==(level,p,g)}, modes)
    for group in groups:
        rounds = sorted(i for k,i in order if k==group)
        expected = (list(range(6))+list(range(24,30))) if group[-1]=='tokens' and group[2]>=64 else list(range(30))
        assert rounds==list(range(-10,0))+expected
        assert Counter(tuple(order[group,i]) for i in expected)==Counter({p:len(expected)//6 for p in permutations(PATHS)})
    assert len({k[:4] for k,i in order})==(40 if folder.name=='full' else 8)
    save(folder.name+'/quarters.csv',quarters)
    quarter_rows=[]
    for (p,name),d in checkpoints.items():
        a,z=zip(*d.values())
        quarter_rows.append(dict(request=SPECIAL[p,256],path=name,**paired(z,a)))
    save(folder.name+'/q4_minus_q1.csv',quarter_rows)
    return data, pooled


def operators(folder):
    assert read(folder/'dispatcher/report.json')['status']=='PASS'
    data=defaultdict(dict)
    for r in csv.DictReader((folder/'raw.csv').open()):
        l=int(r['L'])
        mode=('wall','event','batch')[int(r['mode'])]
        k=('native',0,0,l,mode,'completed_ms' if mode=='wall' else 'event_ms')
        assert r['S'] in ('1','32') and int(r['repeat']) not in data[k,'c1' if r['S']=='1' else 's32']
        data[k,('c1' if r['S']=='1' else 's32')][int(r['repeat'])]=float(r['us'])/1000
    for r in read(folder/'dispatcher/report.json')['rows']:
        if r['round']<0:continue
        for k,v in r.items():
            if k.endswith('_us'):
                key=('dispatcher',0,0,r['length'],r['mode'],k[:-3]+'_ms')
                assert r['round'] not in data[key,r['path']]
                data[key,r['path']][r['round']]=v/1000
    expected = {(level,0,0,l,mode,metric) for level in ('dispatcher','native')
                for l in (32,512,2048) for mode in ('wall','event','batch')
                for metric in (('completed_ms','api_ms') if mode=='wall' and level=='dispatcher'
                                else ('completed_ms',) if mode=='wall' else ('event_ms',))}
    complete(data, ((k,n) for k in expected for n in ('c1','s32')))
    for values in data.values():
        complete(values, range(32))
    return data,{}


def aggregate(folder):
    stage=folder.name
    data,pooled=operators(folder) if stage in ('before','after') else observations(folder)
    stats, pairs=[],[]
    def meta(k):
        return dict(stage=stage,level=k[0],p=k[1],g=k[2],l=k[3],mode=k[4],metric=k[5])
    for k in sorted({k for k,n in data}):
        bypath={name:[xs[i] for i in sorted(xs)] for (key,name),xs in data.items() if key==k}
        group = [(n,sorted(xs)) for (key,n),xs in data.items() if key==k]
        assert all(rounds == group[0][1] for _,rounds in group), k
        if stage in ('full','repeat'):
            complete(bypath, PATHS)
            if len(group[0][1]) != (12 if k[4]=='tokens' and k[2]>=64 else 30):
                raise ValueError(f'Missing samples for {k}')
        for name,xs in bypath.items():
            stats.append(dict(**meta(k),path=name,**summary(xs)))
        if k[-1] in ('tokens_per_second','prompt_per_s','ms_per_token','finish_ms'):continue
        for a,b in [('c1','s32'),('sdpa','s32'),('sdpa','c1')]:
            if a in bypath and b in bypath:
                pairs.append(dict(**meta(k),left=a,right=b,**paired(bypath[a],bypath[b])))
    for (k,name),xs in pooled.items():
        stats.append(dict(**meta(k+('pooled_itl_ms',)),path=name,**summary(xs)))
    save(stage+'/summary.csv',stats)
    save(stage+'/paired.csv',pairs)
    if stage=='full':
        for subset,filename in [(stats,'special'),(pairs,'special_pairs')]:
            save(filename+'.csv',(dict(request=SPECIAL[r['p'],r['g']],**r) for r in subset
                                    if (r['p'],r['g']) in SPECIAL))
    return stats,pairs


def solve(x, y):
    # Small normal equations, x scaled in 1024-token units.
    cols = list(zip(*x))
    dot = lambda a,b: sum(i*j for i,j in zip(a,b))
    matrix = [[dot(a,b) for b in cols]+[dot(a,y)] for a in cols]
    for i in range(len(cols)):
        j=max(range(i,len(cols)),key=lambda j:abs(matrix[j][i]))
        matrix[i],matrix[j]=matrix[j],matrix[i]
        matrix[i]=[a/matrix[i][i] for a in matrix[i]]
        for j in range(len(cols)):
            if j!=i:
                matrix[j]=[a-matrix[j][i]*b for a,b in zip(matrix[j],matrix[i])]
    return [row[-1] for row in matrix]


def fit(rows):
    fits=[]
    residuals=[]
    def regress(label, pts, fn):
        xs,ys=zip(*pts)
        design=[fn(x/1024) for x in xs]
        beta=solve(design,ys)
        predict=lambda b,x:sum(p*q for p,q in zip(b,x))
        err=[a-predict(beta,v) for a,v in zip(ys,design)]
        loo=[]
        for i in range(len(ys)):
            try:
                b=solve(design[:i]+design[i+1:],ys[:i]+ys[i+1:])
                loo.append(ys[i]-predict(b,design[i]))
            except ZeroDivisionError:
                pass
        rmse=lambda v:sqrt(mean(a*a for a in v))
        fits.append(dict(path=name,model=label,n=len(pts),a=beta[0],
                         b_per_token=beta[1]/1024 if len(beta)>1 else 0,
                         c_per_token2=beta[2]/1024**2 if len(beta)>2 else 0,
                         rmse_ms=rmse(err),loo_rmse_ms=rmse(loo) if len(loo)==len(ys) else None,
                         r2=1-sum(e*e for e in err)/sum((v-mean(ys))**2 for v in ys)))
        for x,y,e in zip(xs,ys,err):
            residuals.append(dict(path=name,model=label,x=x,observed_ms=y,predicted_ms=y-e,residual_ms=e))
        return lambda x:predict(beta,fn(x/1024))
    for name in PATHS:
        for level in ['prefill','decode','engine']:
            metric='tpot_ms' if level=='engine' else 'completed_ms'
            pts=sorted((r['p']+r['g']/2 if level=='engine' else r['l'],r['median']) for r in rows
                       if r['level']==level and r['metric']==metric and r['path']==name
                       and r['mode']==('tokens' if level=='engine' else 'wall'))
            regress(level+'_constant',pts,lambda x:[1])
            regress(level+'_linear',pts,lambda x:[1,x])
            if level=='prefill':
                regress('prefill_quadratic',pts,lambda x:[1,x,x*x])
            if level=='decode':
                regress('decode_hinge1024',pts,lambda x:[1,max(0,x-1)])
            if level=='engine':
                train=[(r['p']+r['g']/2,r['median']) for r in rows if r['path']==name and
                       r['metric']=='tpot_ms' and r['g'] in (16,64)]
                pred=regress('engine_train_16_64',train,lambda x:[1,x])
                for p in [31,1792]:
                    y=next(r['median'] for r in rows if r['path']==name and r['p']==p and
                           r['g']==256 and r['metric']=='tpot_ms')
                    residuals.append(dict(path=name,model='heldout_256',x=p+128,
                                          observed_ms=y,predicted_ms=pred(p+128),residual_ms=y-pred(p+128)))
    save('fits.csv',fits)
    save('residuals.csv',residuals)


def run():
    stages = ('before','full','repeat','after')
    audits=[]
    for stage in stages:
        folder=ROOT/stage
        if stage in ('repeat','full'):
            r=read(folder/'report.json')
            assert r['status']=='PASS'
            audits.append(audit(folder))
            print(audits[-1])
        stats,pairs=aggregate(folder)
        if stage=='full':
            fit(stats)
        print(stage, len(stats),len(pairs))
    save('correctness.csv',audits)
