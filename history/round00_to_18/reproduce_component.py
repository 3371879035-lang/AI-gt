"""Replay and retrain one explicitly selected frozen R5-R8 model."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import importlib,json,sys,time,hashlib,gc
import numpy as np,pandas as pd,joblib
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
tag=sys.argv[1]
plans={
 'R05':('round5_research_checkpoint','', 'round5_model','Round5Regressor','experiments/round5_model.joblib','experiments/research_result_not_for_submission.csv'),
 'R06':('round6_research_checkpoint','research','round6_model','Round6Regressor','research/models/round6_model.joblib','research/results/round6_research_predictions.csv'),
 'R07':('round7_research_checkpoint','work','round7_model','Round7Regressor','work/models/round7_model.joblib','work/results/round7_research_predictions.csv'),
 'R08':('round8_research_checkpoint','round8','round8_model','Round8Regressor','round8/models/round8_model.joblib','round8/results/round8_research_predictions.csv'),
}
folder,code,module_name,class_name,model_name,expected_name=plans[tag]
pkg=ROOT/tag/folder
sys.path.insert(0,str(pkg/code))
if tag=='R05':sys.path.insert(0,str(pkg/'baseline'))
module=importlib.import_module(module_name)
from baseline_model import FEATURES
data=ROOT/'official_data'
def load(kind):
    return pd.read_csv(data/kind/f'{kind}_samples.csv').merge(pd.read_csv(data/kind/f'{kind}_features.csv'),on='sample_id',validate='one_to_one',sort=False)
train=load('train');test=load('test');X=train[FEATURES];y=train[['tap_iron','tap_time_len']].to_numpy();xt=test[FEATURES]
expected=pd.read_csv(pkg/expected_name)
assert expected.sample_id.tolist()==test.sample_id.tolist()
result=dict(round=tag,source_module=str(Path(module.__file__)),expected_csv=str(pkg/expected_name),phases={})
def save(phase,prediction):
    assert prediction.shape==(548,2) and np.isfinite(prediction).all()
    path=ROOT/tag/(phase+'.csv')
    pd.DataFrame(dict(sample_id=test.sample_id,pred_tap_iron=prediction[:,0],pred_tap_time_len=prediction[:,1])).to_csv(path,index=False,float_format='%.10f',lineterminator='\n')
    q=pd.read_csv(path).iloc[:,1:].to_numpy();delta=np.abs(q-expected.iloc[:,1:].to_numpy())
    result['phases'][phase]=dict(csv=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),max_abs_difference=delta.max(0).tolist(),mean_abs_difference=delta.mean(0).tolist(),bytes_equal=path.read_bytes()==(pkg/expected_name).read_bytes())
    (ROOT/tag/'reproduction.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(tag,phase,json.dumps(result['phases'][phase]),flush=True)
with threadpool_limits(1):
    started=time.time();original=joblib.load(pkg/model_name);save('replay',original.predict(xt));del original;gc.collect()
    print(tag,'training frozen model',flush=True)
    estimator=getattr(module,class_name)().fit(X,y)
    prediction=estimator.predict(xt);save('retrained',prediction)
    joblib.dump(estimator,ROOT/tag/'retrained_model.joblib',compress=3)
    reloaded=joblib.load(ROOT/tag/'retrained_model.joblib').predict(xt)
    assert np.array_equal(prediction,reloaded)
    save('retrained_replay',reloaded)
result['retrained_reload_exact']=True
result['seconds']=time.time()-started
(ROOT/tag/'reproduction.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
