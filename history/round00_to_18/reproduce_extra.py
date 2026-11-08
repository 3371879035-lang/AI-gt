"""Refit the three early auxiliary candidates with their original frozen CLIs."""
from pathlib import Path
import os,sys,json,time,subprocess,hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
tag=sys.argv[1]
entry,args,reference={
    'extra_independent_v1':('predict.py',[],'supplied_result.csv'),
    'extra_independent_v2':('predict.py',[],'supplied_result.csv'),
    'extra_derived_softplus':('run.py',['train'],'research_result.csv'),
}[tag]
base=ROOT/tag
dest=base/'retrained'
command=[sys.executable,'-X','utf8',str(base/entry),*args,
         '--data-dir',str(ROOT/'official_data'),'--out-dir',str(dest)]
os.environ['PYTHONPATH']=str(ROOT/'io_compat')
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
started=time.time()
log=base/'train.log'
print(tag,'train started',flush=True)
with log.open('w',encoding='utf-8') as f:
    result=subprocess.run(command,cwd=base,stdout=f,stderr=subprocess.STDOUT)
record=dict(round=tag,commands=[dict(phase='train',command=command,log=str(log),exit_code=result.returncode)],comparisons={},historical_full_model_included=False)
if result.returncode:
    (base/'reproduction.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(log.read_text(encoding='utf-8'),flush=True)
    raise subprocess.CalledProcessError(result.returncode,command)
a=pd.read_csv(base/reference);path=dest/'result.csv';b=pd.read_csv(path)
assert len(b)==548 and a.sample_id.tolist()==b.sample_id.tolist()
delta=np.abs(a.iloc[:,1:].to_numpy()-b.iloc[:,1:].to_numpy())
record['comparisons']['main']={'train':dict(path=str(path),max_abs_difference=delta.max(0).tolist(),mean_abs_difference=delta.mean(0).tolist(),bytes_equal=(base/reference).read_bytes()==path.read_bytes(),csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest())}
record['seconds']=time.time()-started
(base/'reproduction.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(record,ensure_ascii=False,indent=2),flush=True)
