"""One resource budget across independently authored structural research lines."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PYTHON = r'D:\python\python.exe'
FOLDS = ['dev0', 'dev1', 'dev2']

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('families', nargs='+')
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    out = HERE / 'runs' / args.run
    if out.exists():
        raise FileExistsError('Refuse to overwrite or double-dispatch a batch')
    out.mkdir(parents=True)
    env = dict(os.environ, PYTHONUTF8='1')
    jobs = []
    for family in args.families:
        base = HERE.parent / family
        for fold in FOLDS:
            subprocess.run([PYTHON, str(base/'research.py'), 'freeze', str(base/'CANDIDATES.json'), '--fold', fold],
                           cwd=REPO, env=env, check=True)
            batch = read(base/'runs'/fold/'BATCH.json')
            for j in batch['scheduler_jobs']:
                jobs.append(dict(j, id=family+'__'+fold+'__'+j['id']))
    write(out/'JOBS.json', jobs)
    write(out/'DISPATCH.json', dict(families=args.families, folds=FOLDS, count=len(jobs),
        jobs_sha256=hashlib.sha256((out/'JOBS.json').read_bytes()).hexdigest(),
        no_rl=True, confirmation_used=False, official_best=96.5067,
        global_resource_budget=True, candidate_source='research agents after actual previous feedback'))
    sys.path.insert(0, str(HERE.parent/'structural_dream_20260927_r04'))
    from resource_scheduler import execute_jobs
    result = execute_jobs(jobs, out/'scheduler', timeout_seconds=1800, reserve_gib=3.,
        reserve_threads=2, target_cpu_percent=85, ramp_interval=4., warmup_seconds=8.)
    print(json.dumps(dict(status=result['status'], counts=result['state']['counts'])), flush=True)
    for family in args.families:
        for fold in FOLDS:
            base = HERE.parent/family
            with (out/(family+'_'+fold+'_feedback.log')).open('w', encoding='utf-8') as log:
                subprocess.run([PYTHON,str(base/'research.py'),'feedback','--fold',fold], cwd=REPO,
                               env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if result['status'] != 'completed':
        raise RuntimeError('Batch incomplete: inspect saved scheduler records')

if __name__ == '__main__':
    main()
