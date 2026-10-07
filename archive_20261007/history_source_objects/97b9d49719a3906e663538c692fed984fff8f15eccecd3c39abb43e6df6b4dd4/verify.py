"""Independent score/ID calculation and fresh checkpoint re-inference from raw ZIPs.
This is an internal verifier, not third-party review; no training occurs here.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,zipfile,io,hashlib,warnings,time
import numpy as np,pandas as pd,joblib
import addon
from learnerclean import FEATURES,TARGETS
from v2io import load_v2,export
from models import derived_predictions,apply_blend
BASE=Path(__file__).resolve().parents[1]
warnings.filterwarnings('ignore',message='X does not have valid feature names')

def score_independent(y,p):
 den0=float(sum(float(a) for a in y[:,0]));den1=float(sum(float(a) for a in y[:,1]))
 w0=sum(abs(float(a)-float(b)) for a,b in zip(y[:,0],p[:,0]))/den0
 w1=sum(abs(float(a)-float(b)) for a,b in zip(y[:,1],p[:,1]))/den1
 return {'score':max(0.,100.-50.*(w0+w1)),'wmape_iron':w0,'wmape_time':w1}

def infer(b,x):
 v=b['views'];A,info=v.all(x)
 ps={k:m.predict(x,v,A) for k,m in b['models'].items()}
 ps.update(derived_predictions(ps,info));return ps

def main():
 t=time.perf_counter();paths=json.loads((BASE/'docs'/'input_paths.json').read_text())
 tr,te,a=load_v2(paths['train'],paths['test']);x=tr[FEATURES+['spout_no']];y=tr[TARGETS].to_numpy(float)
 original=json.loads((BASE/'docs'/'audit.json').read_text())
 assert original['source_zip_sha256']==a['source_zip_sha256']
 assert len(tr)==2754 and len(te)==322 and te.sample_id.str.startswith('R2S2_TEST_').all()
 nmodels=0;nrecords=0;maxdiff=0.;nsplits=0
 for path in sorted((BASE/'models').glob('*.joblib')):
    b=joblib.load(path);nmodels+=len(b['models'])
    assert b['source_sha']==a['source_zip_sha256']
    assert b['views'].n_train_==len(b['train_indices'])
    if 'val_indices' in b:
      assert not set(b['train_indices'])&set(b['val_indices'])
      xx=x.iloc[b['val_indices']].reset_index(drop=True);tag=b['tag'];fold=b['fold'];nsplits+=1
      pfile=BASE/'results'/f'{tag}_f{fold}_pred.npz'
      expected=np.load(pfile);new=infer(b,xx)
      for k,p in new.items():
        d=float(np.max(np.abs(p-expected[k])));maxdiff=max(d,maxdiff)
        assert d<1e-7,(path.name,k,d)
        nrecords+=1
      expected_report=json.loads((BASE/'results'/f'{tag}_f{fold}.json').read_text())
      for row in expected_report['rows']:
        independent=score_independent(y[b['val_indices']],new[row['case']])
        for key,v in independent.items():assert abs(v-row[key])<1e-9,(path,key)
    else:
      new=infer(b,te[FEATURES+['spout_no']]);expected=np.load(BASE/'results'/f"test_seed{b['seed']}.npz")
      for k,p in new.items():
        d=float(np.max(np.abs(p-expected[k])));maxdiff=max(d,maxdiff)
        assert d<1e-7,(path.name,k,d)
        nrecords+=1
 # Rebuild deployed blend from independently reloaded full models.
 allpred={}
 for seed in [42,137,271]:
    new=infer(joblib.load(BASE/'models'/f'final_{seed}.joblib'),te[FEATURES+['spout_no']])
    for k,p in new.items():allpred.setdefault(k,[]).append(p)
 pp={k:np.mean(v,axis=0) for k,v in allpred.items()}
 sel=json.loads((BASE/'docs'/'FINAL_FROZEN_SELECTION.json').read_text())
 pp['selected_blend']=apply_blend(pp,sel['recipe'])
 pp['selected_separate']=np.c_[pp[sel['best_per_target'][0]][:,0],pp[sel['best_per_target'][1]][:,1]]
 outdir=BASE/'verification_output';outdir.mkdir(exist_ok=True)
 verified=[]
 manifest=json.loads((BASE/'results'/'export_manifest.json').read_text())
 for name,e in manifest.items():
    p=BASE/'submission'/name/'求放过_bf_tap_predict_round2.zip'
    with zipfile.ZipFile(p) as z:
      assert z.namelist()==['result.csv'];b=z.read('result.csv');df=pd.read_csv(io.BytesIO(b))
    assert len(df)==322 and df.sample_id.tolist()==te.sample_id.tolist() and df.sample_id.is_unique
    assert list(df)==['sample_id','pred_tap_iron','pred_tap_time_len']
    assert np.isfinite(df.iloc[:,1:].to_numpy()).all() and (df.iloc[:,1:]>=0).all().all()
    assert hashlib.sha256(b).hexdigest()==e['csv_sha256']
    rere=outdir/(name+'.zip')
    if rere.exists():rere.unlink()
    export(te.sample_id,pp[e['case']],rere)
    assert rere.read_bytes()==p.read_bytes()
    verified.append({'name':name,'case':e['case'],'rows':322,'zip_sha256':e['zip_sha256']})
 report={'source_hashes_unchanged':True,'checkpoint_bundles_loaded':len(list((BASE/'models').glob('*.joblib'))),
         'model_objects_loaded':nmodels,'prediction_arrays_verified':nrecords,'split_checks':nsplits,
         'max_prediction_reload_difference':maxdiff,'exports':verified,'seconds':time.perf_counter()-t,
         'scope':'internal second scoring implementation and checkpoint re-inference; not independent third-party review'}
 (BASE/'results'/'VERIFIED.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
