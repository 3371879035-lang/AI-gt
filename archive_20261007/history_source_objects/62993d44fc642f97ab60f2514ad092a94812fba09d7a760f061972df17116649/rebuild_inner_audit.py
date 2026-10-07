"""One audited inner trajectory in its actual original/repaired source process.

Outputs audit evidence only; never writes or replaces training artifacts.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,pickle,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def same(a,b):
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b
def run(a):
    base=Path(a.artifact);r=read(base/'RESULT.json');source=Path(a.source)
    if r['stage']!='inner' or r['config']['max_layers']!=64:raise ValueError('Actual complete64 inner required')
    for n,h in r['sources'].items():
        if sha(source/n)!=h:raise ValueError('Actual source binding mismatch')
    if sha(a.data)!=r['data_sha256']:raise ValueError('Actual FIT capsule drift')
    sys.path.insert(0,str(source));from rfr_model import RFRModel
    d=dict(np.load(a.data,allow_pickle=False));actual=pickle.loads((base/'model.pkl').read_bytes())
    with threadpool_limits(1):
        m=RFRModel(r['config']);hist=m.fit(d['fit_x'],d['fit_y'],selection=(d['query_x'],d['selection_y']),seed=a.seed,fit_ids=d['fit_ids'])
    if hist['curves']!=read(base/'CURVES.json') or not same(m.__dict__,actual.__dict__):raise ValueError('Actual source full64 trajectory/tensors differ')
    pred=np.load(base/'prediction.npz',allow_pickle=False)['prediction']
    if not np.array_equal(m.predict(d['query_x']),pred):raise ValueError('Selected prediction differs')
    fallback=getattr(sys.modules.get('high_precision'),'EVENTS',[])
    if 'high_precision_fallbacks' in r and fallback!=r['high_precision_fallbacks']:raise ValueError('Actual fallback events differ')
    out=dict(id=r['id'],full64_curves_exact=True,selected_tensors_exact=True,selected_prediction_exact=True,actual_source=str(source),actual_fallback_events_exact=True,
         fallback_count=len(fallback),training_artifacts_written=False)
    Path(a.receipt).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--artifact',required=True);p.add_argument('--source',required=True);p.add_argument('--data',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--receipt',required=True);run(p.parse_args())
