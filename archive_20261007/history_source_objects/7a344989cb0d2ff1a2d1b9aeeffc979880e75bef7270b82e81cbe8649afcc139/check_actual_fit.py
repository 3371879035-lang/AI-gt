import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import hashlib,json
from pathlib import Path
import numpy as np
from rfr_model import RFRModel
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'history_mechanism'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def main():
    session=read(OLD/'SESSION.json');rows=[]
    for fold,plan in session['plans'].items():
        d=dict(np.load(plan['inner'],allow_pickle=False));source=OLD/'results'/f'inner_RFR_absolute_{fold}'
        cfg=read(source/'RESULT.json')['config'];legacy=RFRModel(cfg)
        hist=legacy.fit(d['fit_x'],d['fit_y'],fixed=2,seed=session['seed'],fit_ids=d['fit_ids'])
        old=read(source/'CURVES.json')[:3]
        for row in old:row.pop('selection')
        if hist['curves']!=old:raise ValueError('Actual original prefix changed')
        cross=RFRModel(dict(cfg,id='RFR_crossfit',mechanism='crossfit_representation'))
        h=cross.fit(d['fit_x'],d['fit_y'],fixed=2,seed=session['seed'],fit_ids=d['fit_ids'])
        if not np.isfinite(cross.predict(d['query_x'])).all():raise ValueError('Actual finite inference')
        rows.append(dict(fold=fold,actual_legacy_prefix_exact=True,FIT_rows=len(d['fit_ids']),query_IDs_absent_from_roles=not any(set(r)&set(d['query_ids']) for r in cross.role_ids),
                         cross_head_stationarity=[r.get('cross_head_stationarity',0) for r in h['curves']],representation_change=[r.get('representation_change_rms',0) for r in h['curves']],source_data_sha256=plan['inner_sha256']))
    gate=dict(passed=True,rows=rows,model_sha256=hashlib.sha256((ROOT/'rfr_model.py').read_bytes()).hexdigest(),actual_FIT_short_checks=6,not_score_evidence=True)
    (ROOT/'ACTUAL_FIT_GATE.json').write_text(json.dumps(gate,indent=2)+'\n',encoding='utf-8');print(json.dumps(gate,indent=2))
if __name__=='__main__':main()
