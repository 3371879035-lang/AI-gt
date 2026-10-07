"""All reproduction outputs must be absent before execution."""
import json, os, subprocess, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'paths.json').read_text('utf-8'))
PY=P['python'];CODE=Path(P['code'])
env=dict(os.environ)
env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONNOUSERSITE='1',
    PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(ROOT/'guard'),COLD_AUDIT_ROOT=str(ROOT),AUDIT_VENV=str(Path(P['python']).parent.parent),
    OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
status={'source_zip_sha256':P['source_zip_sha256'],'started':time.time(),'runs':[]}
def save():
    (ROOT/'evidence'/'runtime_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
def execute(label,command,cwd,work=None):
    if work is not None and work.exists(): raise RuntimeError('Refusing existing output directory: '+str(work))
    row={'mode':label,'command':command,'work':str(work) if work else None,
         'initially_absent':work is None or not work.exists(),'started':time.time(),'returncode':None}
    status['runs'].append(row)
    with (ROOT/'logs'/(label+'_run.log')).open('w',encoding='utf-8') as log:
        proc=subprocess.Popen(command,cwd=str(cwd),env=env,stdout=log,stderr=subprocess.STDOUT)
        row['pid']=proc.pid;save()
        row['returncode']=proc.wait()
    row['finished']=time.time();row['seconds']=row['finished']-row['started'];save()
    print(label+' finished: '+str(row['returncode'])+' in '+str(round(row['seconds'],2))+' seconds',flush=True)
    if row['returncode']: raise SystemExit(row['returncode'])
save()
for mode,workers in [('frozen',1),('full',P['workers'])]:
    work=ROOT/(mode+'_work')
    execute(mode,[PY,'-X','utf8','-B',str(CODE/'reproduce_end_to_end.py'),'--data-dir',str(ROOT/'data'),
        '--mode',mode,'--work',str(work),'--workers',str(workers)],CODE,work)
execute('tests',[PY,'-X','utf8','-B','-m','pytest',str(CODE/'iron_pipeline'/'tests'),'-q','-p','no:cacheprovider'],ROOT)
status['finished']=time.time();save()
