def run():
    """Offline SVG charts, rendered with only the Python standard library."""
    import csv
    from collections import defaultdict
    from html import escape
    import json
    from math import ceil, floor, log10
    from pathlib import Path
    from statistics import median, quantiles
    import xml.etree.ElementTree as ET
    base = Path('.')
    dest = base / 'charts'
    dest.mkdir(exist_ok=True)

    def read(path):
        return list(csv.DictReader((base / path).open()))
    rows = read('full/summary.csv')
    paired = {stage: read(stage + '/paired.csv') for stage in ('before', 'after', 'full', 'repeat')}
    N = rows[0]['n']
    M = next((x['n'] for x in rows if x['metric'] == 'tpot_ms' and x['g'] == '256'))
    K = paired['before'][0]['n']
    colors = ['#205ab2', '#c74917', '#008169']
    names = ['SDPA', 'C1-V2', 'Split-KV S32']
    keys = ['sdpa', 'c1', 's32']
    ink = '#102c46'
    secondary = '#46647e'
    svg = []
    W = 1160

    def text(x, y, v, size=15, fill=ink, anchor='start', bold=400):
        v = str(v).replace('{N}', str(N)).replace('{K}', str(K))
        svg.append(f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" text-anchor="{anchor}" font-weight="{bold}">{escape(str(v))}</text>')

    def line(x, y, u, v, c, w=1):
        svg.append(f'<path d="M{x:.2f},{y:.2f} L{u:.2f},{v:.2f}" stroke="{c}" stroke-width="{w}"/>')

    def begin(title, note, labels=names):
        nonlocal svg
        svg = ['<rect width="100%" height="100%" fill="#f5f8fc"/>']
        text(42, 36, 'CUDAOPERATOR   /   M07.4-B     •     FULL MATRIX     /     FP32     /     B1     /     4 LAYERS', 13, secondary, bold=600)
        text(42, 79, title, 30, bold=700)
        text(42, 108, note.format(N=N, M=M, K=K), 16, secondary)
        for (i, label) in enumerate(labels):
            x = 44 + 350 * i
            line(x, 137, x + 24, 137, colors[i], 4)
            text(x + 35, 142, label.format(N=N, M=M, K=K), 15, bold=600)

    def save(file, h):
        text(45, h - 18, 'Eager execution    /    Capacity 2048    /    No samples removed    /    Hover over points for details', 13, secondary)
        body = ''.join(svg)
        output = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}" font-family="DejaVu Sans, Arial, sans-serif">{body}</svg>'
        ET.fromstring(output)
        (dest / (file + '.svg')).write_text(output)

    def interval(r):
        return tuple((float(r[k]) for k in ('median', 'p25', 'p75')))

    def panel(top, caption, xlabel, labels, series, *, height=310, zero=0, join=True, dense=False):
        (x0, x1) = (120, 1090)
        (y0, y1) = (top + 50, top + height + 50)
        svg.append(f'<rect x="32" y="{top}" width="1096" height="{height + 118}" rx="12" fill="white"/>')
        text(55, top + 29, caption, 17, bold=600)
        vals = [v for s in series for x in s for v in x]
        (lo, hi) = (min(0, min(vals)), max(0, max(vals), zero))
        z = (hi - lo) / 5 or 1
        unit = 10 ** floor(log10(z))
        step = ceil(z / unit * 2) * unit / 2
        lo = floor(lo / step) * step
        hi = ceil(hi / step) * step

        def yy(v):
            return y1 - (v - lo) / (hi - lo) * height

        def xx(i):
            return x0 + (i + 0.5) * (x1 - x0) / len(labels)
        for i in range(1 + round((hi - lo) / step)):
            v = lo + step * i
            line(x0, yy(v), x1, yy(v), '#dce7ef')
            text(x0 - 12, yy(v) + 5, f'{v:.4g}', 13, secondary, 'end')
        line(x0, yy(zero), x1, yy(zero), '#687c90', 1.6)
        for (i, label) in enumerate(labels):
            if not dense or i % 32 == 0 or i == len(labels) - 1:
                text(xx(i), y1 + 24, label, 13, secondary, 'middle')
        text((x1 + x0) / 2, y1 + 52, xlabel, 14, secondary, 'middle')
        for (j, s) in enumerate(series):
            assert len(s) == len(labels)
            last = None
            for (i, (m, a, b)) in enumerate(s):
                c = colors[j]
                off = 0 if dense else (j - (len(series) - 1) / 2) * min(10, 140 / len(s))
                (x, y) = (xx(i) + off, yy(m))
                if join and last:
                    line(*last, x, y, c, 1.7)
                last = (x, y)
                line(x, yy(a), x, yy(b), c, 1.5)
                if not dense:
                    for h in (a, b):
                        line(x - 4, yy(h), x + 4, yy(h), c, 1.6)
                svg.append(f'<circle cx="{x}" cy="{y}" r="{(1.5 if dense else 4)}" fill="{c}"><title>{labels[i]} · {m:.5g} [{a:.5g}, {b:.5g}]</title></circle>')

    def points(level, metric, mode, path):
        return [r for r in rows if r['level'] == level and r['mode'] == mode and (r['metric'] == metric) and (r['path'] == path)]
    for (file, title, lvl, metric, unit) in [('01-prefill', 'Prefill latency', 'prefill', 'completed_ms', 'Stream completed · ms'), ('02-throughput', 'Prefill throughput', 'prefill', 'prompt_per_s', 'Prompt tokens / second'), ('03-decode', 'Single-step decode latency', 'decode', 'completed_ms', 'Stream completed · ms')]:
        begin(title, 'Median and interquartile range per backend · n={N} each · Full matrix process')
        data = [sorted(points(lvl, metric, 'wall', key), key=lambda r: int(r['l'])) for key in keys]
        panel(166, unit, 'Prompt tokens P' if lvl == 'prefill' else 'Final KV length L', [r['l'] for r in data[0]], [[interval(r) for r in d] for d in data], height=390)
        save(file, 725)

    begin('Decode linear fits', 'Full · fit to per-length medians · categorical spacing · descriptive only')
    models = {r['path']: r for r in read('fits.csv') if r['model']=='decode_linear'}
    lengths = [r['l'] for r in data[0]]
    series = []
    for key in keys:
        fit = models[key]
        predicted = [float(fit['a'])+float(fit['b_per_token'])*int(x) for x in lengths]
        series.append([(v,v,v) for v in predicted])
    panel(166, 'Predicted Stream Completed · ms', 'Final KV length L', lengths, series, height=390)
    save('09-linear',725)

    def pairs(stage, level, metric, mode):
        return sorted([r for r in paired[stage] if r['level'] == level and r['mode'] == mode and (r['metric'] == metric) and (r['left'] == 'c1') and (r['right'] == 's32')], key=lambda r: int(r['l']))
    begin('Decode difference by KV length', 'C1 − S32, stream completed · Positive favors S32 · n={N} pairs per point · Full matrix process', ['Paired median + 95% bootstrap CI', 'Block bootstrap, length 6'])
    d = pairs('full', 'decode', 'completed_ms', 'wall')
    panel(166, 'Paired difference · ms', 'Final KV length L', [r['l'] for r in d], [[(float(r['median']), float(r[p + 'low']), float(r[p + 'high'])) for r in d] for p in ['', 'block_']], height=365, join=False)
    save('04-paired', 700)

    def engine(metric, mode, p, g):
        return [interval(next((r for r in points('engine', metric, mode, k) if int(r['p']) == p and int(r['g']) == g))) for k in keys]
    begin('Generation latency by budget', 'Uninstrumented API return · Median and IQR · n={N} · P denotes prompt length · Panels use distinct scales')
    ps = [1, 31, 128, 512, 1024, 1984]
    for (j, g) in enumerate([1, 16, 64, 256]):
        prompts = ps + [2048] if g == 1 else [31, 1792] if g == 256 else ps
        panel(165 + 370 * j, f'G = {g} · E2E ms', 'Prompt tokens P', prompts, list(zip(*[engine('api_ms', 'wall', p, g) for p in prompts])), height=235, join=False)
    save('05-generation', 1660)
    begin('Host token timing', 'Separate instrumented requests · Median and IQR · n={N} for G≤16, n={M} for G≥64 · TPOT excludes first token')
    for (j, (metric, g)) in enumerate([('ttft_ms', 1), ('ttft_ms', 64), ('tpot_ms', 16), ('tpot_ms', 64), ('ttft_ms', 256), ('tpot_ms', 256)]):
        prompts = [31, 1792] if g == 256 else ps + ([2048] if g == 1 else [])
        panel(165 + 335 * j, f"G = {g} · {metric.split('_')[0].upper()} ms", 'Prompt tokens P', prompts, list(zip(*[engine(metric, 'tokens', p, g) for p in prompts])), height=200, join=False)
    save('06-tokens', 2190)
    raw = defaultdict(list)
    for line0 in (base / 'full/samples.jsonl').open():
        r = json.loads(line0)
        if r['budget'] == 256 and r['mode'] == 'tokens' and (r['iteration'] >= 0):
            raw[r['prompt'], r['path']].append(r['itl_ms'])
    begin('Requests B and C · all 255 decode positions', 'Per-position median and IQR · n={M} requests per path · No smoothing · Same-request intervals may be correlated')
    for (i, p) in enumerate([31, 1792]):
        data = []
        for k in keys:
            assert len(raw[p, k]) == 12
            data.append([(median(v), *quantiles(v, n=4, method='inclusive')[::2]) for v in zip(*raw[p, k])])
        panel(165 + 485 * i, f'P = {p} · G = 256 · ITL ms', 'Final KV length L', list(range(p + 1, p + 256)), data, height=340, dense=True)
    save('07-itl', 1155)
    begin('Speedup across execution boundaries', 'C1 / S32 · Median of paired ratios and 95% bootstrap CI · Values above 1 favor S32 · Independent processes', ['Before / full matrix', 'After / repeat'])
    for (i, (lvl, mode, metric, caption)) in enumerate([('native', 'batch', 'event_ms', 'Native · 32-call Event average · n={K}'), ('dispatcher', 'batch', 'event_ms', 'Dispatcher · 32-call Event average · n={K}'), ('decode', 'wall', 'completed_ms', 'DecoderModel · isolated stream completed · n={N}'), ('engine', 'wall', 'api_ms', 'Engine · whole request API return · n={N}')]):
        stages = ('before', 'after') if i < 2 else ('full', 'repeat')

        def lookup(stage):
            return {f"{r['p']} / {r['g']}" if i == 3 else r['l']: r for r in pairs(stage, lvl, metric, mode)}
        labels = list(lookup(stages[1]))
        series = [[tuple((float(lookup(st)[k][j]) for j in ('median_ratio', 'ratio_low', 'ratio_high'))) for k in labels] for st in stages]
        panel(165 + 350 * i, caption, 'P / G' if i == 3 else 'Final KV length L', labels, series, height=215, zero=1, join=False)
    save('08-layers', 1580)
    from pathlib import Path
    from html import escape
    import csv
    root = Path('.')
    lines = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n    <title>M07.4-B · CudaOperator</title><style>body{max-width:1160px;margin:auto;padding:24px;background:#f5f8fc;color:#102c46;font:16px/1.65 system-ui}a{color:#205ab2;margin-right:15px}svg{max-width:100%;height:auto}section{overflow:auto;margin:20px 0}table{width:100%;font:14px monospace;white-space:nowrap;border-collapse:collapse;background:white}th,td{padding:8px;text-align:right;border-bottom:1px solid #dae4ef}tr:hover{background:#e9f2fe}th{background:#102c46;color:white}h2{margin-top:40px}</style>\n    <h1>M07.4-B · 推理性能基线</h1><p>RTX 3060 Laptop GPU · PyTorch 2.6.0+cu124 · FP32 · 每组 30 个正式样本。Prefill 和 Decode 使用 Stream Completed，Engine 使用 API Return。所有差值均为逐轮配对的 C1 减 S32，中位数为正表示 S32 更快。区间为普通配对 Bootstrap 95% CI。主进程与复测独立展示。</p>']
    for name in ['primary.csv', 'full/summary.csv', 'full/paired.csv', 'repeat/paired.csv', 'fits.csv', 'crossings.csv', 'environment.csv']:
        lines.append(f'<a href="{name}">{name}</a>')
    rows = list(csv.DictReader((root / 'primary.csv').open()))
    for (stage, label) in [('full', '主进程'), ('repeat', '独立复测')]:
        lines.append('<h2>' + label + ' · 中位数（ms）</h2><section><table><tr>' + ''.join(('<th>' + h + '</th>' for h in ['Workload', 'SDPA', 'C1', 'S32', 'Δ', '95% CI', 'S32 胜率'])) + '</tr>')
        for r in rows:
            if r['stage'] != stage:
                continue
            tag = r['level'] + ' ' + (r['p'] + '/' + r['g'] if r['level'] == 'engine' else r['l'])
            fmt = lambda key: f'{float(r[key]):.3f}'
            cells = [tag, *map(fmt, ['sdpa', 'c1', 's32', 'c1_s32_median']), fmt('c1_s32_low') + ' … ' + fmt('c1_s32_high'), f"{float(r['c1_s32_win_right']):.1%}"]
            lines.append('<tr>' + ''.join(('<td>' + escape(x) + '</td>' for x in cells)) + '</tr>')
        lines.append('</table></section>')
    for f in sorted((root / 'charts').glob('*.svg')):
        lines.append(f'<section>{f.read_text()}<a href="charts/{f.name}">{f.name}</a></section>')
    (root / 'index.html').write_text('\n'.join(lines) + '</html>')
