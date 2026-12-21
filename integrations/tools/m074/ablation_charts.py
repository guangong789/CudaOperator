def run():
    import json, csv
    from pathlib import Path
    from html import escape

    def load(n):
        return list(csv.DictReader(open(n + '.csv')))
    nav = []
    colors = ['#375989', '#ce602a', '#17836d', '#7d55b7']
    cases = [('31', '1'), ('31', '16'), ('512', '64'), ('31', '256'), ('1792', '256')]
    labels = ['SDPA', 'C1', 'S32']

    def text(x, y, t, c='#1d3043', s=15, a='start', weight=400):
        return f'<text x="{x}" y="{y}" fill="{c}" font-size="{s}" font-weight="{weight}" text-anchor="{a}">{escape(str(t))}</text>'

    def line(x, y, u, v, c='#dae2ea', w=1):
        return f'<path stroke="{c}" stroke-width="{w}" d="M{x} {y} L{u} {v}"/>'

    def rect(x, y, w, h, c):
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>'

    def finish(name, title, subtitle, body, h):
        src = f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{h}" viewBox="0 0 1100 {h}" font-family="system-ui,sans-serif">' + rect(0, 0, 1100, h, 'white') + text(35, 39, title, s=24, weight=650) + text(35, 68, subtitle, '#526276') + body + '</svg>'
        Path(name + '.svg').write_text(src)
        nav.append((name, title, src))

    def chart(n, title, note, legend, rows, base=0):
        height = 25 * len(legend) + 23
        values = [z for (_, ys) in rows for (m, l, h) in ys for z in (m, l, h)] + [base]
        (mn, mx) = (min(values), max(values))
        X = lambda x: 218 + 710 * (x - mn) / max(1e-08, mx - mn)
        b = ''.join((rect(37 + j * 245, 92, 13, 13, colors[j]) + text(58 + j * 245, 104, t) for (j, t) in enumerate(legend)))
        for (i, (label, ys)) in enumerate(rows):
            top = 128 + i * height
            b += line(35, top, 1060, top) + text(35, top + height / 2 + 4, label, s=15, weight=600) + line(X(base), top + 5, X(base), top + height - 5, '#91a2b5')
            for (j, (m, l, h)) in enumerate(ys):
                y = top + 21 + j * 25
                b += rect(min(X(m), X(base)), y - 6, max(0.8, abs(X(m) - X(base))), 12, colors[j])
                if h > l:
                    b += line(X(l), y, X(h), y, '#172839', 2) + line(X(l), y - 4, X(l), y + 4, '#172839') + line(X(h), y - 4, X(h), y + 4, '#172839')
                b += text(1050, y + 5, f'{m:,.3f}', colors[j], 15, 'end', 600)
        finish(n, title, note, b, 145 + height * len(rows))

    def pt(x):
        return (x, x, x)

    def timeline():
        db = json.load(open('intervals.json'))
        b = ''
        for (j, c) in enumerate([colors[0], colors[1], colors[2], colors[3]]):
            b += rect(37 + j * 236, 90, 14, 14, c) + text(57 + j * 236, 103, ['Kernel launch', 'Stream sync', 'Attention', 'Other kernel'][j])
        for (i, k) in enumerate(['c1_A', 'c1_D', 's32_A', 's32_D']):
            d = db['run_' + k]
            l = d['steps'][0][0]
            y = 140 + i * 122
            b += text(35, y, k.replace('_', ' ').upper(), weight=650)
            for j in range(9):
                u = 150 + j * 110
                b += line(u, y - 10, u, y + 75) + text(u, y + 93, str(j * 5) + ' ms', s=12, a='middle')

            def bar(a, e, index):
                if e < l or a > l + 40000000:
                    return ''
                return rect(150 + 22 * (max(l, a) - l) / 1000000.0, y + (12 if index < 2 else 47), max(0.25, 22 * (min(e, l + 40000000) - max(l, a)) / 1000000.0), 19, colors[index])
            for (a, e, t, c, f) in d['k']:
                b += bar(c, f, 0) + bar(a, e, 3 - t)
            for (a, e) in d['sync']:
                b += bar(a, e, 1)
            for (j, (a, e)) in enumerate(d['steps']):
                if a - l < 40000000:
                    x = 150 + 22 * (a - l) / 1000000.0
                    b += line(x, y + 3, x, y + 70, '#79889b') + text(x, y, 'P' if not j else j, s=12)
            b += text(45, y + 27, 'Host API') + text(45, y + 62, 'GPU')
        finish('09-timeline', 'Cross-token submission  /  P1792 G16', 'First 40 ms from prefill NVTX start. Vertical marks show host forward starts. Minimum visible width 0.25 px.', b, 638)

    def traces():
        r = load('runtime')
        for (n, title, note, keys) in [('07-sync', 'Host waits per request', 'Nsight Systems · P1792 G16 · Stream synchronizations inside generate only.', ['sync']), ('08-active', 'Kernel activity and gaps', 'µs per decode · first decode kernel through last argmax, divided by 15. Gaps include copies.', ['active_us', 'gap_us'])]:
            chart(n, title, note, keys, [(x['path'].upper() + '  /  ' + x['v'], [pt(float(x[k])) for k in keys]) for x in r])
        timeline()

    def results():
        eff = {(x['run'], x['p'], x['g'], x['path'], x['effect']): x for x in load('effects') if x['metric'] == 'api_ms'}

        def interval(key, k):
            row = eff[(*key, k)]
            return tuple((float(row[q]) for q in ['median', 'b1_lo', 'b1_hi']))
        latency = {(x['p'], x['g'], x['path'], x['v']): float(x['median']) for x in load('absolute') if x['run'] == 'main' and x['metric'] == 'api_ms'}
        paths = ['sdpa', 'c1', 's32']
        for (j, n) in enumerate(paths):
            chart('01-' + n, labels[j] + '  /  E2E API return', 'Median ms · paired rounds (n in absolute.csv) · includes host tokens and request teardown', list('ABCD'), [(p + ' / ' + g, [pt(latency[p, g, n, v]) for v in 'ABCD']) for (p, g) in cases])
        rows = [(p + ' / ' + g + '  ' + n.upper(), ('main', p, g, n)) for (p, g) in cases for n in paths]
        note = 'Paired medians · lines show 95% paired bootstrap intervals · P / G'
        chart('02-speed', 'Speedup vs production A', note + ' · ratio', ['A/B', 'A/C', 'A/D'], [(l, [interval(k, 'speed_' + v) for v in 'BCD']) for (l, k) in rows], 1)
        chart('03-conditional', 'Conditional savings  /  ms', note, ['X alone', 'X given Y', 'Y alone', 'Y given X'], [(l, [interval(k, v) for v in ['X', 'X_given_Y', 'Y', 'Y_given_X']]) for (l, k) in rows])
        chart('04-interaction', 'Interaction benefit  /  ms', note + ' · B + C − A − D', ['Main process'], [(l, [interval(k, 'I')]) for (l, k) in rows])
        pairs = [(p + ' / ' + g + '  ' + r, (r, p, g, 'pair')) for r in ('main', 'repeat') for (p, g) in (cases if r == 'main' else cases[-2:])]
        chart('05-backends', 'C1 − S32  /  ms', note + ' · positive favors S32', list('ABCD'), [(l, [interval(k, v) for v in 'ABCD']) for (l, k) in pairs])
        chart('06-recovery', 'Request C  /  relative recovery in ms', note, ['C1 − S32 (A)', 'C1 − S32 (D)', 'D gap − A gap'], [(l, [interval(k, v) for v in ('A', 'D', 'Recovery')]) for (l, k) in pairs if k[1] == '1792'])
    if Path('effects.csv').exists():
        results()
    traces()
    from .queue_plot import draw
    draw(finish)
    Path('index.html').write_text('<!doctype html><meta charset="utf-8"><title>M07.4-C</title><style>body{font:16px system-ui;background:#edf3f7;color:#153155;max-width:1100px;margin:auto;padding:18px}svg{width:100%;height:auto;margin:15px 0}a{display:inline-block;color:#315b8c;padding:5px}</style><h1>M07.4-C · 同步消融与关键路径</h1><p>FP32 · 单请求 · A 生产，B 可信 Decode，C 设备端收集，D 组合。正节省值代表耗时降低。Trace 单独采集。</p>' + ''.join((f'<a href="#{n}">{t}</a>' for (n, t, _) in nav)) + ''.join((f'<section id="{n}">{src}</section>' for (n, t, src) in nav)))
