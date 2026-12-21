import csv
from pathlib import Path


def render():
    rows = [r for r in csv.DictReader(open('before/summary.csv')) if r['mode']=='batch']
    scale = 450/max(float(r['median']) for r in rows)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="480">',
           '<text x="20" y="28">Smoke / median Event ms per call (32 submissions, independent samples)</text>']
    for i,r in enumerate(rows):
        y = 65+i*34
        label = f"{r['level']} / {r['path']} / L={r['l']} / n={r['n']}"
        width = float(r['median'])*scale
        svg.append(f'<text x="20" y="{y}">{label}</text><rect x="315" y="{y-13}" '
                   f'width="{width}" height="14" fill="#11786d"/>'
                   f'<text x="780" y="{y}">{float(r["median"]):.5f}</text>')
    Path('operators.svg').write_text(''.join(svg)+'</svg>')
