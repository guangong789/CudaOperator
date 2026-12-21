import json
from pathlib import Path
from .trace import outstanding


def draw(finish):
    traces = json.loads(Path('intervals.json').read_text())
    body = ''
    for i, tag in enumerate(('c1_A','c1_D','s32_A','s32_D')):
        data = traces['run_'+tag]
        kernels = data['k']
        start = data['steps'][1][0]
        ends = sorted(x[1] for x in kernels)
        points = [((k[4]-start)/1e6, outstanding(ends,j,k[4]))
                  for j,k in enumerate(kernels) if k[3]>=start]
        peak = max(y for x,y in points)
        span = points[-1][0]
        base = 200+i*140
        xy = ' '.join(f'{155+870*x/span:.2f},{base-95*y/peak:.2f}' for x,y in points)
        body += f'<text x="35" y="{base-55}">{tag.upper()}</text>'
        body += f'<text x="35" y="{base-30}">peak {peak}</text>'
        body += f'<polyline fill="none" stroke="#216889" points="{xy}"/>'
        body += f'<text x="155" y="{base+18}">0</text><text x="955" y="{base+18}">{span:.1f} ms</text>'
    finish('10-queue','Outstanding kernels at launch return',
           'P1792 G16 · from decode 1 · independent axes 0 to peak · timestamp estimate only',body,660)
