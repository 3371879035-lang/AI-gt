from __future__ import annotations
import csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CANON=Path(r'D:/AI+钢铁/research/gpu_breakthrough_20261003/matched_controls_v2/capsule/source/canonical/source/work/v20y_final_20260926')
sys.path.insert(0,str(CANON))
from v16_pipeline import fit_pipeline, predict_pipeline

def sha_bytes(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_obj(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read_data(root):
    s=pd.read_csv(Path(root)/'train_samples.csv'); f=pd.read_csv(Path(root)/'train_features.csv')
    d=s.merge(f,on='sample_id',how='left',sort=False,validate='one_to_one')
    assert d.sample_id.is_unique and len(d)==2754
    assert np.isfinite(d[['tap_iron','tap_time_len']].to_numpy(float)).all()
    return d
def folds(d,seed=742):
    rng=np.random.default_rng(seed); out=[[] for _ in range(3)]
    for c in (1,2):
        ix=np.flatnonzero(d.spout_no.to_numpy()==c); rng.shuffle(ix)
        for j,i in enumerate(ix): out[j%3].append(int(i))
    return [np.array(sorted(x),dtype=int) for x in out]
def metric(y,p):
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'local_score':float(100-50*w.sum())}
def main():
    ap=__import__('argparse').ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--output',required=True); a=ap.parse_args()
    out=Path(a.output).resolve(); out.mkdir(parents=True,exist_ok=True)
    d=read_data(a.data); fs=folds(d); source={p.name:sha_bytes(p) for p in sorted(CANON.glob('*.py'))}
    manifest={'schema':'parent_anchored_operator_parent_oof_v1','created_utc':time.time(),'seed':742,'nfold':3,'source_sha256':source,'features_sha256':sha_bytes(Path(a.data)/'train_features.csv'),'samples_sha256':sha_bytes(Path(a.data)/'train_samples.csv'),'query_truth_present':False,'official_score_used':False}
    (out/'PARENT_DRIVER.json').write_text(json.dumps({'pid':os.getpid(),'created':time.time(),'exe':sys.executable,'cmdline':sys.argv,'data':str(Path(a.data).resolve()),'query_truth_present':False},indent=2),encoding='utf-8')
    res=[]
    for fi,held in enumerate(fs):
        train=np.array(sorted(set(range(len(d)))-set(held)),dtype=int)
        tr=d.iloc[train].reset_index(drop=True); va=d.iloc[held].reset_index(drop=True)
        t0=time.time(); bundle=fit_pipeline(tr); p_tr=predict_pipeline(bundle,tr); p_va=predict_pipeline(bundle,va)
        y_tr=tr[['tap_iron','tap_time_len']].to_numpy(float); y_va=va[['tap_iron','tap_time_len']].to_numpy(float)
        fo=out/f'fold{fi}'; fo.mkdir(exist_ok=True)
        np.savez_compressed(fo/'parent_predictions.npz',train_pred=p_tr,held_pred=p_va,train_y=y_tr,held_y=y_va,train_indices=train,held_indices=held)
        rec={'fold':fi,'train_n':len(train),'held_n':len(held),'train_ids_sha256':sha_obj(tr.sample_id.astype(str).tolist()),'held_ids_sha256':sha_obj(va.sample_id.astype(str).tolist()),'train_metrics':metric(y_tr,p_tr),'held_metrics':metric(y_va,p_va),'npz_sha256':sha_bytes(fo/'parent_predictions.npz'),'elapsed_seconds':time.time()-t0}
        (fo/'RESULT.json').write_text(json.dumps(rec,indent=2,allow_nan=False),encoding='utf-8'); res.append(rec)
    manifest['results']=res; manifest['aggregate_held']= {k:float(np.mean([r['held_metrics'][k] for r in res])) for k in ('wmape_iron','wmape_time','local_score')}; manifest['result_sha256']=sha_obj(manifest)
    (out/'PARENT_OOF_COMPLETED.json').write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
if __name__=='__main__': main()
