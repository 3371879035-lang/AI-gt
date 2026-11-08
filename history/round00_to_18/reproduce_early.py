"""Run the retained R1 implementation and the original R2-R4 entry points."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import hashlib,json,subprocess,sys,time
import joblib,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'official_data'
records=[]

def compare(expected,actual):
    a=pd.read_csv(expected);b=pd.read_csv(actual)
    assert a.sample_id.tolist()==b.sample_id.tolist() and len(b)==548
    delta=np.abs(a.iloc[:,1:].to_numpy()-b.iloc[:,1:].to_numpy())
    raw=actual.read_bytes();normalized=raw.replace(b'\r\n',b'\n')
    actual.write_bytes(normalized)
    return dict(expected=str(expected),actual=str(actual),max_abs_difference=delta.max(0).tolist(),mean_abs_difference=delta.mean(0).tolist(),numeric_equal=bool(np.array_equal(a.iloc[:,1:].to_numpy(),b.iloc[:,1:].to_numpy())),csv_sha256=hashlib.sha256(normalized).hexdigest(),expected_sha256=hashlib.sha256(expected.read_bytes()).hexdigest(),bytes_equal=normalized==expected.read_bytes(),line_endings_normalized=raw!=normalized)

def commit(record):
    records.append(record)
    (ROOT/'early_results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(record,ensure_ascii=False),flush=True)

pkg=ROOT/'R02/semifinal_solution_round2'
sys.path.insert(0,str(pkg))
from run import load_split
from baseline_model import SemifinalRegressor
train=load_split(DATA,'train');test=load_split(DATA,'test')
out=ROOT/'R01';out.mkdir(exist_ok=True)
started=time.time()
with threadpool_limits(2):
    model=SemifinalRegressor().fit(train,train[['tap_iron','tap_time_len']].to_numpy())
    prediction=model.predict(test)
    joblib.dump(model,out/'model.joblib',compress=3)
    replay=joblib.load(out/'model.joblib').predict(test)
    expected=joblib.load(pkg/'outputs/model.joblib').base_.predict(test)
assert np.array_equal(prediction,replay)
pd.DataFrame(dict(sample_id=test.sample_id,pred_tap_iron=prediction[:,0],pred_tap_time_len=prediction[:,1])).to_csv(out/'result.csv',index=False,float_format='%.10f',lineterminator='\n')
commit(dict(round='R01',scope='R1 retained inside R2 baseline_model.py; standalone original R1 CSV absent',training_seconds=time.time()-started,reload_exact=True,max_abs_difference_from_packaged_R1_component=np.abs(expected-prediction).max(0).tolist(),csv_sha256=hashlib.sha256((out/'result.csv').read_bytes()).hexdigest()))

for tag,folder in [('R02','semifinal_solution_round2'),('R03','semifinal_solution_round3'),('R04','semifinal_solution_round4')]:
    pkg=ROOT/tag/folder
    phases=[('predict',pkg/'outputs/model.joblib',ROOT/tag/'replay'),('train',None,ROOT/tag/'retrained'),('predict',ROOT/tag/'retrained/model.joblib',ROOT/tag/'retrained_replay')]
    commands=[];started=time.time()
    for mode,model_file,out in phases:
        command=[sys.executable,'-X','utf8',str(pkg/'run.py'),mode,'--data-dir',str(DATA),'--output-dir',str(out),'--threads','2']
        if model_file is not None:command+=['--model',str(model_file)]
        print(tag,mode,str(out),flush=True)
        subprocess.run(command,cwd=pkg,check=True,stdout=sys.stdout,stderr=sys.stderr)
        commands.append(command)
    record=dict(round=tag,commands=commands,seconds=time.time()-started,candidates={})
    for suffix in (['a','b'] if tag=='R04' else ['']):
        relative=Path(suffix)/'result.csv'
        expected=pkg/'outputs'/relative
        record['candidates'][suffix or 'main']={phase:compare(expected,ROOT/tag/phase/relative) for phase in ['replay','retrained','retrained_replay']}
    commit(record)
