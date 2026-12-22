"""Fresh process per measurement. Only child processes import torch."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
INFERENCE = 'integrations.inference.'
TOOLS = 'integrations.tools.m074.'


def run(stage, dest):
    env = dict(os.environ, CUDAOPERATOR_BUILD_DIR=str(dest/'extension'), OMP_NUM_THREADS='4')
    py = [sys.executable, '-B', '-u']

    def execute(label, args, cwd=ROOT, output=None):
        with (dest/(label+'.log')).open('x') as log:
            if output is None:
                subprocess.run(args, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                return
            with output.open('x') as data:
                subprocess.run(args, cwd=cwd, env=env, stdout=data, stderr=log, check=True)

    def module(name, *args):
        return [*py,'-m',INFERENCE+name,*args]

    def structured(label, code):
        # Ninja writes to stdout, so keep its messages in the process log.
        target = dest/(label+'.jsonl')
        execute(label,[*py,'-c',code])
        with target.open('x') as f:
            for line in (dest/(label+'.log')).read_text().splitlines():
                if line.startswith(('{','[')) and line[1:2]=='"':
                    print(line,file=f)
        if not target.stat().st_size:
            raise ValueError(f'No structured output from {label}')

    def profile(label, args):
        nsys = os.environ.get('NSYS','/usr/local/bin/nsys' if Path('/usr/local/bin/nsys').exists() else 'nsys')
        execute(label,[nsys,'profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',
                       '--capture-range=cudaProfilerApi','--capture-range-end=stop','--export=sqlite',
                       '-o',dest/label,*args])

    if stage != 'collect-c':
        execute('build',['bash',HERE/'native/build.sh',dest/'bin'])

    def native(folder):
        if folder != dest:
            folder.mkdir()
        execute(folder.name+'-native',[dest/'bin/ordinary'],folder,folder/'raw.csv')

    def matrix(mode, folder):
        execute(folder.parent.name+'-'+mode,module('benchmarks.benchmark_matrix',mode,folder))

    def diagnose(tag, suite, *args):
        execute(tag,module('benchmarks.diagnose_inference',suite,'--dest',dest/tag,*args))

    if stage in ('native','smoke'):
        native(dest)
        if stage=='smoke':
            matrix('operators',dest/'dispatcher')
            code = (f'import runpy,sys,pathlib; import {INFERENCE}benchmarks.benchmark_timing as timing; '
                    'timing.ROOT=pathlib.Path(sys.argv.pop()); '
                    f'runpy.run_module("{INFERENCE}benchmarks.benchmark",run_name="__main__")')
            execute('pilot',[*py,'-c',code,'--prefill','31','--decode','32','--generation','31:3',
                             '--warmup','1','--samples','6',dest])
            structured('variants',f'from {TOOLS}collect import smoke; smoke()')
    elif stage=='collect-b':
        for phase in ('before','after'):
            native(dest/phase)
            matrix('operators',dest/phase/'dispatcher')
            if phase=='before':
                for tag in ('full','repeat'):
                    matrix(tag,dest/tag)
    elif stage=='collect-a1':
        diagnose('timeline','timeline')
        profile('newtarget',module('benchmarks.diagnose_inference','nsys','--dest',dest/'nsys26'))
        for suffix in ('','2'):
            folder=dest/('native'+suffix)
            native(folder)
            diagnose('decode'+suffix,'decode','--inputs',folder)
        diagnose('balanced','prefill')
        diagnose('balanced2','prefill','--prompts','31')
        diagnose('overlap','overlap')
        diagnose('plateau','overlap','--sizes','512','1024','1536')
    else:
        structured('validate',f'import runpy,sys; sys.argv=["validate_ablation","validate"]; '
                   f'runpy.run_module("{INFERENCE}experiments.validate_ablation",run_name="__main__")')
        profile('trace',module('experiments.validate_ablation','timeline'))
        structured('prof',f'from {TOOLS}scalar_profile import run; run()')
        for name in ('main','repeat'):
            code = (f'import runpy,sys,pathlib; import {INFERENCE}experiments.ablation as a; '
                    'a.ROOT_C=pathlib.Path(sys.argv.pop()); '
                    f'runpy.run_module("{INFERENCE}experiments.benchmark_ablation",run_name="__main__")')
            execute(name,[*py,'-c',code,name,dest])
        structured('diagnostics',f'from {TOOLS}diagnostics import run; run()')
    print(stage,'PASS',dest)


def smoke():
    import torch
    from integrations.inference.experiments.ablation import setup
    from integrations.testing.inference_support import tokens, greedy_reference
    from integrations.inference.experiments.validate_ablation import inspect_run
    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        paths=setup()
        ids=tokens(31)
        expected, ref=greedy_reference(paths['sdpa']['A'].model,ids,3)
        for name,variants in paths.items():
            baseline=None
            for v,engine in variants.items():
                scores=inspect_run(engine,v,ids,3,name,expected,torch.cat(ref),baseline)
                if v=='A':
                    baseline=scores
