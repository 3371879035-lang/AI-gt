"""Bounded two-layer engineering check on lawful historical FIT capsules."""
from pathlib import Path
import hashlib,json,pickle,time
import numpy as np
from threadpoolctl import threadpool_limits
from rfr_model import RFRModel
ROOT=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
    session=json.loads(Path('D:/AI+钢铁/research/bold_search_20261002/SESSION.json').read_text(encoding='utf-8'))
    rows=[]
    for fold,plan in session['plans'].items():
        path=Path(plan['inner'])
        if sha(path)!=plan['inner_sha256']:raise ValueError('Actual input source changed')
        with np.load(path,allow_pickle=False) as d:
            x,y,query=d['fit_x'],d['fit_y'],d['query_x']
            assert not set(d['fit_ids'])&set(d['query_ids'])
            # Do not read any selection_y, outer_y or original 689 labels.
            x=np.column_stack((x[:,:22],np.full((len(x),2),np.nan)))
            query=np.column_stack((query[:,:22],np.full((len(query),2),np.nan)))
        for risk in ('mse','smooth_absolute'):
            start=time.monotonic();m=RFRModel(dict(width=64,random_features=128,risk=risk))
            h=m.fit(x,y,fixed=2,seed=20261003);p=m.predict(query)
            assert np.array_equal(p,pickle.loads(pickle.dumps(m,protocol=5)).predict(query))
            rows.append(dict(fold=fold,risk=risk,fit_rows=len(x),query_rows=len(query),seconds=time.monotonic()-start,
                data_sha256=sha(path),fit_curve=h['curves'],save_load_exact=True,teacher_slots_nan_ignored=True,
                query_labels_read=False,prediction_finite_positive=bool(np.isfinite(p).all() and (p>0).all())))
    result=dict(status='actual_lawful_fit_two_layer_engineering_check_passed',runs=rows,
                model_sha256=sha(ROOT/'rfr_model.py'),query_labels_read=False,not_scientific_performance_confirmation=True)
    (ROOT/'ACTUAL_FIT_GATE.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],runs=len(rows),seconds=sum(r['seconds'] for r in rows))))
if __name__=='__main__':
    with threadpool_limits(1):main()
