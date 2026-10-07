"""Two finite engineering pipelines under the shared-machine resource budget."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import subprocess
import sys
import time
import traceback
from pathlib import Path
from datetime import datetime
import psutil
from common import ROOT, PYTHON, read, write, sha, identity, alive

SOURCE=ROOT/'full_export_v7'
HOME=SOURCE/'pipelines'
NAMES=('magnitude_time4','magnitude_dual12')


def one(name):
    build=SOURCE/'builds'/name
    script=build/'export.py'
    for action in ('train','infer','verify'):
        run=subprocess.run([str(PYTHON),'-X','utf8','-B',str(script),action,'--build',str(build)],
                           cwd=build,timeout=1800)
        if run.returncode:
            raise RuntimeError(f'{name} {action} failed; no readiness claim')
    if read(build/'READY_SUBMISSION.json')['state']!='READY_SUBMISSION':
        raise RuntimeError('Missing actual full export readiness')


def run():
    HOME.mkdir(exist_ok=True)
    lock=HOME/'DRIVER.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(HOME/'DRIVER.json',dict(identity=identity(os.getpid()),started=datetime.now().astimezone().isoformat()))
    try:
        if (HOME/'REPORT.json').exists():
            raise RuntimeError('Completed pipelines cannot be restarted')
        gate=read(SOURCE/'READY.json')
        if gate.get('root_independent_tiny_tests',{}).get('passed')!=9:
            raise ValueError('Root-reviewed updated exporter gate is missing')
        for filename,digest in gate['source_hashes'].items():
            if sha(SOURCE/filename)!=digest:
                raise ValueError('Changed reviewed export source')
        # Only new local private builds; never resume or overwrite a partial
        # fit automatically. A failure requires its own identity/log diagnosis.
        for name in NAMES:
            build=SOURCE/'builds'/name
            if build.exists():
                raise FileExistsError('Existing build requires review: '+str(build))
            result=subprocess.run([str(PYTHON),'-X','utf8','-B',str(SOURCE/'export.py'),
                                   'prepare','--candidate',name,'--build',str(build)],
                                  cwd=SOURCE,capture_output=True,text=True,encoding='utf8',timeout=180)
            (HOME/(name+'_prepare.log')).write_text(result.stdout+'\n'+result.stderr,encoding='utf8')
            if result.returncode:
                raise RuntimeError('Full source preparation failed: '+name)
        pending=list(NAMES);active={};failed=[];peak=0
        while pending or active:
            for name,(proc,log,ident) in list(active.items()):
                if proc.poll() is not None:
                    log.close();del active[name]
                    if proc.returncode:failed.append(name)
            cpu=psutil.cpu_percent(interval=.5);free=psutil.virtual_memory().available/2**30
            budget=read(ROOT/'SETTINGS.json')
            if (pending and cpu<budget['start_below_cpu_percent'] and free>budget['minimum_free_gb']
                and len(active)<min(2,budget['max_workers'])):
                name=pending.pop(0)
                log=(HOME/(name+'.log')).open('w',encoding='utf8')
                proc=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(Path(__file__)),'one','--name',name],
                                     cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                active[name]=(proc,log,identity(proc.pid));peak=max(peak,len(active))
            write(HOME/'LIVE.json',dict(running={k:v[2] for k,v in active.items()},queued=len(pending),
                  cpu_percent=cpu,free_gb=free,peak_parallel=peak,updated=datetime.now().astimezone().isoformat()))
            time.sleep(.5)
        if failed:
            raise RuntimeError('Failed pipelines need review: '+str(failed))
        # Aggregate evidence only: no prediction vectors, labels or weight data.
        ready=[read(SOURCE/'builds'/name/'READY_SUBMISSION.json') for name in NAMES]
        write(HOME/'REPORT.json',dict(status='two_full_pipelines_completed',candidates=ready,
              peak_parallel=peak,official_score_used=False,proven_better_than_C063=False,
              finished=datetime.now().astimezone().isoformat()))
    except Exception:
        write(HOME/'FAILED.json',dict(traceback=traceback.format_exc(),ready_submission=False))
        raise
    finally:
        lock.unlink(missing_ok=True)


def launch():
    HOME.mkdir(exist_ok=True)
    if (HOME/'REPORT.json').exists() or (HOME/'FAILED.json').exists() or (HOME/'DRIVER.lock').exists():
        raise RuntimeError('Completed/failed/locked pipeline must not be duplicated')
    if (HOME/'DRIVER.json').exists() and alive(read(HOME/'DRIVER.json')['identity']):
        raise RuntimeError('Own pipeline already running')
    log=(HOME/'driver.log').open('a',encoding='utf8')
    process=subprocess.Popen([str(PYTHON),'-X','utf8','-B',str(Path(__file__)),'run'],cwd=ROOT,
                             stdout=log,stderr=subprocess.STDOUT,
                             creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    print(identity(process.pid))


def snapshot():
    driver=read(HOME/'DRIVER.json') if (HOME/'DRIVER.json').exists() else None
    print(dict(driver_alive=bool(driver and alive(driver['identity'])),
               live=read(HOME/'LIVE.json') if (HOME/'LIVE.json').exists() else None,
               completed=(HOME/'REPORT.json').exists(),failed=(HOME/'FAILED.json').exists()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['run','launch','snapshot','one'])
    parser.add_argument('--name',choices=NAMES);args=parser.parse_args()
    if args.mode=='one':one(args.name)
    else:globals()[args.mode]()
