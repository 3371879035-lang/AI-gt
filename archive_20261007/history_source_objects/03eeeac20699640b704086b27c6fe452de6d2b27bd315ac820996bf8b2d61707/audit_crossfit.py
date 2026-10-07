"""Read-only artifact audit; three fixed representatives rebuild full64 FIT.

Representatives were fixed before this audit, after aggregates were visible.
This is an engineering replication plan, not blind scientific preregistration.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,pickle,sys,time,traceback
from pathlib import Path
import numpy as np,psutil
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def same(a,b):
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b
def main():
    if any((ROOT/n).exists() for n in ('AUDIT_DRIVER.json','AUDIT_COMPLETED.json','AUDIT_FAILED.json')):raise FileExistsError('Audit already launched')
    p=psutil.Process(os.getpid());write(ROOT/'AUDIT_DRIVER.json',dict(pid=p.pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline(),source_sha256=sha(__file__)))
    start=time.monotonic()
    try:
        s=read(ROOT/'SESSION.json');sys.path.insert(0,s['snapshot'])
        from rfr_model import RFRModel,metric
        selected=[f'inner_RFR_crossfit_dev{i}' for i in range(3)]
        write(ROOT/'AUDIT_PLAN.json',dict(artifacts=12,full64_representatives=selected,scope='Representatives fixed before audit after aggregate visible; not scientific blind preregistration; other9 artifacts not retrained'))
        gate=read(ROOT/'PRE_METRIC_GATE.json')
        if not gate['passed'] or gate['query_truth_opened']:raise ValueError('Prior blind gate absent')
        for name,h in s['sources'].items():
            if sha(Path(s['snapshot'])/name)!=h:raise ValueError('Frozen source drift')
        out=[]
        with threadpool_limits(1):
            for rp in sorted((ROOT/'results').glob('*/RESULT.json')):
                r=read(rp);base=rp.parent;d=dict(np.load(s['plans'][r['fold']][r['stage']],allow_pickle=False))
                if r['sources']!=s['sources'] or r['data_sha256']!=s['plans'][r['fold']][r['stage']+'_sha256']:raise ValueError('Source/data binding')
                if sha(s['plans'][r['fold']][r['stage']])!=r['data_sha256']:raise ValueError('Data changed')
                for name,field in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
                    if sha(base/name)!=r[field]:raise ValueError('Artifact changed '+r['id'])
                pred=dict(np.load(base/'prediction.npz',allow_pickle=False));model=pickle.loads((base/'model.pkl').read_bytes())
                if set(d['fit_ids'])&set(d['query_ids']) or not np.array_equal(pred['query_ids'],d['query_ids']):raise ValueError('ID isolation')
                if not np.array_equal(model.predict(d['query_x']),pred['prediction']):raise ValueError('Saved inference mismatch')
                if r['stage']=='inner':
                    if metric(d['selection_y'],pred['prediction'])!=r['metrics']:raise ValueError('Inner metric differs')
                else:
                    if set(d)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Outer schema')
                    ref=s['metric_refs'][r['fold']]
                    if sha(ref['path'])!=ref['sha256']:raise ValueError('Locked truth changed')
                    truth=dict(np.load(ref['path'],allow_pickle=False));rows=[q for q in read(ROOT/'REPORT.json')['rows'] if q['job_id']==r['id']]
                    if len(rows)!=1 or metric(truth['y'],pred['prediction'])!=rows[0]['metrics']:raise ValueError('Outer metric differs')
                rebuilt=False
                if r['id'] in selected:
                    m=RFRModel(r['config']);hist=m.fit(d['fit_x'],d['fit_y'],selection=(d['query_x'],d['selection_y']),seed=s['seed'],fit_ids=d['fit_ids'])
                    if hist['curves']!=read(base/'CURVES.json') or not same(m.__dict__,model.__dict__) or not np.array_equal(m.predict(d['query_x']),pred['prediction']):raise ValueError('Full64 deterministic rebuild mismatch '+r['id'])
                    rebuilt=True
                out.append(dict(id=r['id'],all_hashes_exact=True,saved_inference_exact=True,dual_metric_exact=True,full64_rebuilt=rebuilt))
        if len(out)!=12 or sum(r['full64_rebuilt'] for r in out)!=3:raise ValueError('Audit scope incomplete')
        write(ROOT/'AUDIT_COMPLETED.json',dict(passed=True,artifacts=out,artifact_count=12,full64_rebuild_count=3,all_artifacts_retrained=False,source_sha256=sha(__file__),elapsed_seconds=time.monotonic()-start))
    except Exception:
        write(ROOT/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
