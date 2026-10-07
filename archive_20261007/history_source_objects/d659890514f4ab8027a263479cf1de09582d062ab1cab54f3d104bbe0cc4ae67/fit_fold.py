"""Validate the exact V18E -> V19A Iron direction with fold-local ancestry."""
from pathlib import Path
import os,sys,json,time,hashlib
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import joblib

ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
SRC=REPO/'research/overnight_20260930/canonical_source/source/work/v20y_final_20260926'
sys.path.insert(0,str(SRC))
from core import read_train,ALL_FEATURES
from v20y_model import V20Y
from v17_pipeline import predict_v17
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    fold=sys.argv[1];start=time.monotonic()
    frozen=json.loads((ROOT/'PROTOCOL.json').read_text('utf-8'))
    protocol=json.loads((REPO/'research/overnight_20260930/data/protocol.json').read_text('utf-8'))
    tr=np.array(protocol['splits'][fold]['train']);va=np.array(protocol['splits'][fold]['valid'])
    assert not set(tr)&set(va)
    data=REPO/'research/t2_full_reproduction_20260930/clean_room_final/T2_model_reproduction/data'
    frame=read_train(data)
    with np.load(REPO/'research/overnight_20260930/data/dataset.npz') as z:
        assert np.array_equal(frame[['tap_iron','tap_time_len']].to_numpy(float),z['y'])
        assert np.array_equal(frame.sample_id.astype(str).to_numpy(),z['ids'].astype(str))
    # This is the only .fit in the validation path. No full-data fitted model is loaded.
    model=V20Y().fit(frame.iloc[tr].copy())
    query=frame.iloc[va][['sample_id']+ALL_FEATURES].copy()
    assert not any(c in query.columns for c in ('tap_iron','tap_time_len'))
    e,a=model.parents(query)
    e=np.array([[float(f'{v:.10f}') for v in row] for row in e])
    a=np.array([[float(f'{v:.10f}') for v in row] for row in a])
    direction=a[:,0]-e[:,0];yi=frame.iloc[va].tap_iron.to_numpy(float)
    baseline=e[:,0]+2.5*direction
    pp=list((REPO/'research/overnight_20260930/data/parents/canonical_fixed_T2_seven_network_v1'/fold).glob('*/predictions.npz'));assert len(pp)==1
    with np.load(pp[0]) as z:
        assert np.array_equal(z['valid_idx'],va)
        parent_max_difference=float(np.max(abs(baseline-z['valid_pred'][:,0])))
    # A mismatch is reported rather than being called an improvement over another parent.
    assert parent_max_difference<1e-7,parent_max_difference
    wb=float(np.sum(abs(yi-baseline))/yi.sum());rows=[]
    for k in frozen['exact_direction_k']:
        candidate=e[:,0]+k*direction
        w=float(np.sum(abs(yi-candidate))/yi.sum())
        rows.append({'k':k,'wmape_iron':w,'score_change_iron_only_vs_k2p5':50*(wb-w),'relative_error_change_percent':100*(w/wb-1)})
    # Peer-model direction, strictly secondary; it does not validate the historical direction.
    peer=predict_v17(model.v17,query)[:,0]
    unscaled=baseline-peer
    mean_step=float(np.mean(abs(direction)))
    peer_direction=unscaled*mean_step/max(float(np.mean(abs(unscaled))),1e-12)
    peer_rows=[]
    for alpha in frozen['peer_alpha']:
        cand=baseline+alpha*peer_direction;w=float(np.sum(abs(yi-cand))/yi.sum())
        peer_rows.append({'alpha':alpha,'wmape_iron':w,'score_change_iron_only_vs_baseline':50*(wb-w)})
    out=ROOT/fold;out.mkdir(exist_ok=True)
    joblib.dump(model,out/'pipeline.joblib',compress=3)
    np.savez_compressed(out/'VALIDATION_PRIVATE.npz',valid_idx=va,y_iron=yi,v18e=e[:,0],v19a=a[:,0],peer_v17=peer)
    report={'fold':fold,'train_rows':len(tr),'validation_rows':len(va),'training_and_validation_disjoint':True,
        'fitted_full_data_model_loaded':False,'query_target_fields':False,'canonical_local_parent_max_difference_tons':parent_max_difference,
        'baseline_k2p5_wmape_iron':wb,'exact_direction':rows,'secondary_peer_direction':peer_rows,
        'mean_absolute_exact_direction_tons':mean_step,'direction_and_parent_recipe':'Exact V20Y.parents V18E and V19A; canonical fold-local T2 Iron recipe',
        'source_sha256':{n:sha(SRC/n) for n in ('v20y_model.py','v17_pipeline.py','v16_pipeline.py','core.py','additive.py')},
        'model_sha256':sha(out/'pipeline.joblib'),'seconds':time.monotonic()-start,'official_score':None,
        'validation_scope':'Historically reused local development folds, not an untouched holdout'}
    (out/'REPORT.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report))

if __name__=='__main__':main()
