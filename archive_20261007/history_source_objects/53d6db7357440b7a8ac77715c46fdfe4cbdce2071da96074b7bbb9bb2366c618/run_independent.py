"""New-run launcher. Original package is untouched; every output starts absent."""
from pathlib import Path
import json, os, subprocess, time, sys
ROOT = Path(__file__).resolve().parent
paths = json.loads((ROOT/'paths.json').read_text(encoding='utf-8-sig'))
PY = Path(paths['python'])
CODE = Path(paths['code'])
env = dict(os.environ)
env.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
           PYTHONPATH=str(ROOT/'guard'), COLD_AUDIT_ROOT=str(ROOT), COLD_RUNTIME_ROOT=str(Path(paths['python']).parents[1]), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
status = {'source_zip_sha256':paths['source_zip_sha256'], 'started':time.time(), 'runs':[]}
def save():
    (ROOT/'evidence'/'runtime_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
def run(mode, workers):
    work = ROOT/(mode+'_work')
    if work.exists():
        raise RuntimeError('Output already exists; refusing reuse: '+str(work))
    command=[str(PY),'-X','utf8','-B',str(CODE/'reproduce_end_to_end.py'),'--data-dir',str(ROOT/'data'),
             '--mode',mode,'--work',str(work),'--workers',str(workers)]
    row={'mode':mode, 'command':command, 'work':str(work), 'initially_absent':True,'started':time.time(), 'returncode':None}
    status['runs'].append(row)
    with (ROOT/'logs'/(mode+'_run.log')).open('w',encoding='utf-8') as log:
        proc=subprocess.Popen(command,cwd=str(CODE),env=env,stdout=log,stderr=subprocess.STDOUT)
        row['pid']=proc.pid; save()
        row['returncode']=proc.wait()
    row['finished']=time.time();row['seconds']=row['finished']-row['started'];save()
    print(mode+' finished: '+str(row['returncode'])+' in '+str(round(row['seconds'],2))+' seconds',flush=True)
    if row['returncode']:
        raise SystemExit(row['returncode'])
save()
run('frozen', 1)
run('full', 8)
status['finished']=time.time();save()

