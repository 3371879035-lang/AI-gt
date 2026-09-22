"""Repeat the selected full-data seed-42 training, never reselect the recipe."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import time,json
import numpy as np,joblib
from addon import AddModel
from models import Views,derived_predictions
from v2io import load_v2
from learnerclean import FEATURES,TARGETS
ROOT=Path(__file__).resolve().parents[1]
def main():
    start=time.perf_counter();paths=json.loads((ROOT/'docs/input_paths.json').read_text())
    train,test,audit=load_v2(paths['train'],paths['test'])
    x=train[FEATURES+['spout_no']]; y=train[TARGETS].to_numpy(float);xt=test[FEATURES+['spout_no']]
    expected=np.load(ROOT/'results/test_seed42.npz');original=joblib.load(ROOT/'models/final_42.joblib')
    v=Views().fit(x);A,_=v.all(x);B,info=v.all(xt);ps={};delta={}
    for key in original['models']:
        m=AddModel(key,seed=42).fit(x,y,v,A);p=m.predict(xt,v,B);ps[key]=p
        delta[key]=float(np.max(np.abs(p-expected[key])))
        assert delta[key]<1e-9,(key,delta[key])
    ps.update(derived_predictions(ps,info))
    for key,p in ps.items():assert np.allclose(p,expected[key],atol=1e-9,rtol=0)
    result={'seed':42,'models_refitted':len(original['models']),'arrays_checked':len(ps),'max_abs_difference':max(delta.values()),'per_model':delta,'seconds':time.perf_counter()-start,'source_sha256':audit['source_zip_sha256']}
    (ROOT/'results/RETRAIN_VERIFIED.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
