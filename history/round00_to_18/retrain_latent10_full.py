"""R10B full refit, including its R8 baseline and three inner calibration fits."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys,time,json,hashlib
ROOT=Path(__file__).resolve().parent;out=ROOT/'R10B'
sys.path.insert(0,str(out/'round10_sat_research_checkpoint/round10'))
from env10 import load_data,FEATURES
from candidate10 import LatentOnlyRegressor
import pandas as pd,numpy as np,joblib
from threadpoolctl import threadpool_limits
train=load_data();test=load_data('test');started=time.time()
with threadpool_limits(1):
    model=LatentOnlyRegressor().fit(train[FEATURES],train[['tap_iron','tap_time_len']].to_numpy())
    pred=model.predict(test[FEATURES]);joblib.dump(model,out/'full_retrained_model.joblib',compress=3)
    reload=joblib.load(out/'full_retrained_model.joblib').predict(test[FEATURES]);assert np.array_equal(pred,reload)
frame=pd.DataFrame(dict(sample_id=test.sample_id,pred_tap_iron=pred[:,0],pred_tap_time_len=pred[:,1]))
path=out/'full_retrained.csv';frame.to_csv(path,index=False,float_format='%.10f',lineterminator='\n')
old=pd.read_csv(out/'supplied_main.csv');assert old.sample_id.tolist()==frame.sample_id.tolist()
diff=np.abs(old.iloc[:,1:].to_numpy()-pd.read_csv(path).iloc[:,1:].to_numpy())
result=dict(scope='Full R8 fit plus three inner R8 fits, then latent correction; original-script correction-only refit recorded separately',seconds=time.time()-started,max_abs_difference=diff.max(0).tolist(),mean_abs_difference=diff.mean(0).tolist(),csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),reload_exact=True)
(out/'full_retraining.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
