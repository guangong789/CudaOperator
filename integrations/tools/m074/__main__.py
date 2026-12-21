"""M07.4 replay. Use a fresh destination. Offline stages need only Python 3.10+."""
import argparse
import os
import shutil
from pathlib import Path
from importlib import import_module
from contextlib import redirect_stdout

OFFLINE = {
    'measurement': ('measurement',),
    'projection': ('projection',),
    'matrix': ('matrix','overview','sensitivity','matrix_charts'),
    'ablation': ('factorial',),
    'timeline': ('timeline',),
    'charts': ('ablation_charts',),
    'operators': (),
}
ONLINE = ('native','smoke','collect-a1','collect-b','collect-c')


def inputs(stage):
    if stage == 'measurement':
        return [f'{x}/results.json' for x in ('balanced','balanced2','decode','decode2','overlap','plateau')] + [
            'native/raw.csv','native2/raw.csv']
    if stage == 'projection':
        return ['newtarget.sqlite','timeline/trace.json']
    if stage == 'timeline':
        return ['trace.sqlite']
    if stage == 'ablation':
        return ['validate.jsonl','diagnostics.jsonl','prof.jsonl'] + [
            f'{run}/{file}' for run in ('main','repeat')
            for file in ('config.json','samples.jsonl','monitor.jsonl')]
    if stage == 'matrix':
        return [f'{run}/{file}' for run in ('full','repeat')
                for file in ('samples.jsonl','preflight.jsonl','report.json')] + [
            f'{run}/{file}' for run in ('before','after') for file in ('raw.csv','dispatcher/report.json')]
    if stage == 'charts':
        return ['effects.csv','absolute.csv','runtime.csv','intervals.json']
    return ['raw.csv','dispatcher/report.json']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=(*OFFLINE,*ONLINE))
    parser.add_argument('--input', type=Path, help='Raw stage directory. For charts use combined ablation and timeline results')
    parser.add_argument('--output', required=True, type=Path, help='New directory only')
    parser.add_argument('--full', action='store_true', help='Authorize long collect-* suites')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Data validation requires assertions')
    stage = args.stage
    dest = args.output.resolve()
    if stage.startswith('collect-') and not args.full:
        parser.error('Long experiment requires --full')
    if stage in OFFLINE:
        if not args.input:
            parser.error('Offline stages require --input')
        source = args.input.resolve()
        files = inputs(stage)
        if stage == 'measurement':
            files.extend(f'{tag}/results.json' for tag in ('prefill','repeat')
                         if (source/tag/'results.json').exists())
        if stage == 'ablation' and (source/'trace.sqlite').exists():
            files.append('trace.sqlite')
        for item in files:
            if not (source/item).is_file():
                parser.error(f'Missing input: {source/item}')
    if dest.exists():
        parser.error(f'Output already exists: {dest}')
    dest.mkdir(parents=True)
    if stage in ONLINE:
        from .collect import run
        return run(stage,dest)
    for item in files:
        (dest/item).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(source/item,dest/item)
    os.chdir(dest)
    modules = OFFLINE[stage]
    if stage == 'ablation' and Path('trace.sqlite').exists():
        modules += ('timeline','ablation_charts')
    with open('analysis.log','x') as log, redirect_stdout(log):
        for name in modules:
            import_module('.'+name,__package__).run()
        if stage == 'operators':
            from .matrix import aggregate
            root = Path('before')
            root.mkdir()
            for file in files:
                (root/file).parent.mkdir(exist_ok=True)
                shutil.copyfile(file,root/file)
            aggregate(root)
            from .smoke_chart import render
            render()
    print(stage,'PASS',dest)


if __name__ == '__main__':
    main()
