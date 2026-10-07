"""Each saved artifact is evaluated in a fresh process with its actual source."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,pickle,sys
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(a):
    out=Path(a.out);source=Path(a.source);r=json.loads((out/'RESULT.json').read_text(encoding='utf-8'))
    for name,h in r['sources'].items():
        if sha(source/name)!=h:raise ValueError('Actual per-job source mismatch')
    for name,field in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
        if sha(out/name)!=r[field]:raise ValueError('Saved artifact changed')
    if sha(a.data)!=r['data_sha256']:raise ValueError('Actual data hash differs')
    d=dict(np.load(a.data,allow_pickle=False));p=dict(np.load(out/'prediction.npz',allow_pickle=False))
    if set(d['fit_ids'])&set(d['query_ids']) or not np.array_equal(d['query_ids'],p['query_ids']):raise ValueError('Actual ID mismatch')
    if r['stage']=='outer' and set(d)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Query truth field')
    sys.path.insert(0,str(source));m=pickle.loads((out/'model.pkl').read_bytes())
    if not np.array_equal(m.predict(d['query_x']),p['prediction']):raise ValueError('Actual-source saved inference differs')
    print(json.dumps(dict(id=r['id'],source=str(source),saved_inference_exact=True)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--source',required=True);p.add_argument('--data',required=True);main(p.parse_args())
