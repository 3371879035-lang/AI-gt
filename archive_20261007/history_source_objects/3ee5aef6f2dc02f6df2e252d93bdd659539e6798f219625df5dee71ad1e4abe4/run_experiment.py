from __future__ import annotations
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,time,sys,hashlib,resource,traceback,warnings
import numpy as np,pandas as pd,joblib
from sklearn.model_selection import train_test_split,StratifiedKFold
from concurrent.futures import ProcessPoolExecutor,as_completed
from v2io import load_v2,metrics
from learnerclean import FEATURES,TARGETS
from models import CONFIG,DERIVED,Views,Model,derived_predictions,choose_blend,apply_blend
warnings.filterwarnings('ignore',message='X does not have valid feature names')
BASE=Path(__file__).resolve().parents[1]
DEFAULT_TRAIN='/mnt/data/62f1d09f-afc4-4eaf-86f6-7f22b6d8fafb.zip'
DEFAULT_TEST='/mnt/data/b3661a03-d657-4a9c-8a0c-96b3c14b31a7.zip'

def load():
    paths=json.loads((BASE/'docs'/'input_paths.json').read_text())
    return load_v2(paths['train'],paths['test'])

def fit_job(task):
    fold,train_idx,val_idx,names,seed,tag=task
    start=time.perf_counter();tr,te,audit=load()
    x=tr[FEATURES+['spout_no']];y=tr[TARGETS].to_numpy(float)
    xt=x.iloc[train_idx].reset_index(drop=True);xv=x.iloc[val_idx].reset_index(drop=True)
    yt=y[train_idx];yv=y[val_idx]
    views=Views().fit(xt);At,it=views.all(xt);Av,iv=views.all(xv)
    fitted={};pred={};rows=[];fail=[]
    logfile=BASE/'logs'/f'{tag}_{fold}.log'
    for k in names:
      s=time.perf_counter()
      try:
        m=Model(k,seed=seed).fit(xt,yt,views,At)
        p=m.predict(xv,views,Av);pt=m.predict(xt,views,At)
        pred[k]=p;fitted[k]=m
        rr=dict(tag=tag,fold=fold,case=k,fit_seconds=time.perf_counter()-s,train_score=metrics(yt,pt)['score'],**metrics(yv,p))
        if m.family=='neural':rr['neural_parameters']=m.m.param_count
        rows.append(rr)
        with logfile.open('a') as f:f.write(json.dumps(rr)+'\n')
      except Exception as e:
        er={'case':k,'error':repr(e),'trace':traceback.format_exc()};fail.append(er)
        with logfile.open('a') as f:f.write(json.dumps(er)+'\n')
    pred.update(derived_predictions(pred,iv))
    for k in DERIVED:
      if k in pred:rows.append(dict(tag=tag,fold=fold,case=k,**metrics(yv,pred[k])))
    bundle={'views':views,'models':fitted,'train_indices':train_idx,'val_indices':val_idx,'seed':seed,'tag':tag,'fold':fold,'source_sha':audit['source_zip_sha256']}
    dest=BASE/'models'/f'{tag}_f{fold}.joblib';joblib.dump(bundle,dest,compress=3)
    np.savez_compressed(BASE/'results'/f'{tag}_f{fold}_pred.npz',indices=val_idx,**pred)
    report={'fold':fold,'rows':rows,'failures':fail,'wall_seconds':time.perf_counter()-start,'rss_highwater_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
    (BASE/'results'/f'{tag}_f{fold}.json').write_text(json.dumps(report,indent=2))
    return report

def run_jobs(jobs,workers=2):
    r=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
      futs=[ex.submit(fit_job,j) for j in jobs]
      for fut in as_completed(futs):
        rr=fut.result();r.append(rr)
        print('DONE fold',rr['fold'],'wall',round(rr['wall_seconds'],1),'failures',len(rr['failures']),flush=True)
    return r

def aggregate(tag,indices):
    tr,te,a=load();y=tr[TARGETS].to_numpy(float)
    paths=sorted((BASE/'results').glob(f'{tag}_f*_pred.npz'));pp={};count=np.zeros(len(tr),int)
    for f in paths:
      z=np.load(f);i=z['indices'];count[i]+=1
      for k in z.files:
        if k=='indices':continue
        if k not in pp:pp[k]=np.full((len(tr),2),np.nan)
        pp[k][i]=z[k]
    assert (count[indices]==1).all()
    pred={k:v[indices] for k,v in pp.items() if np.isfinite(v[indices]).all()}
    rows=[dict(case=k,**metrics(y[indices],p)) for k,p in pred.items()]
    pd.DataFrame(rows).sort_values('score',ascending=False).to_csv(BASE/'results'/f'{tag}_summary.csv',index=False)
    np.savez_compressed(BASE/'results'/f'{tag}_oof.npz',indices=indices,**pred)
    return pred

def prepare():
    tr,te,a=load();tr.to_csv(BASE/'data'/'train_normalized.csv',index=False);te.to_csv(BASE/'data'/'test_normalized.csv',index=False)
    (BASE/'docs'/'audit.json').write_text(json.dumps(a,ensure_ascii=False,indent=2))
    # Sorting makes splits invariant to archive row order; IDs never predict outcomes.
    ordered=np.argsort(tr.sample_id.to_numpy())
    dev,hold=train_test_split(ordered,test_size=.2,random_state=2026092207,stratify=tr.spout_no.iloc[ordered])
    dev=np.sort(dev);hold=np.sort(hold)
    folds=[]
    for f,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=2026092208).split(dev,tr.spout_no.iloc[dev])):
      folds.append({'fold':f,'train':dev[a].tolist(),'val':dev[b].tolist()})
    plan={'development':dev.tolist(),'confirmation':hold.tolist(),'folds':folds,'split_seed':2026092207,'fold_seed':2026092208}
    (BASE/'docs'/'splits.json').write_text(json.dumps(plan))
    (BASE/'docs'/'frozen_configs.json').write_text(json.dumps({'models':CONFIG,'derived':DERIVED,'neural_epochs':'fixed; no validation early stop','freeze_unix':time.time()},indent=2))
    print('PREPARED',len(dev),len(hold),len(CONFIG),'fit configs',len(DERIVED),'derived',flush=True)
    return plan

def main():
    if not (BASE/'docs'/'input_paths.json').exists():
      (BASE/'docs'/'input_paths.json').write_text(json.dumps({'train':DEFAULT_TRAIN,'test':DEFAULT_TEST}))
    plan=prepare();jobs=[(f['fold'],np.array(f['train']),np.array(f['val']),list(CONFIG),42,'dev') for f in plan['folds']]
    start=time.perf_counter();rr=run_jobs(jobs)
    if any(r['failures'] for r in rr):raise RuntimeError('Candidate failure: inspect logs; no silent selection')
    dev=np.array(plan['development']);ps=aggregate('dev',dev)
    tr,te,a=load();y=tr[TARGETS].to_numpy(float)[dev]
    recipe=choose_blend(y,ps)
    best=[min(ps,key=lambda k:np.mean(np.abs(ps[k][:,j]-y[:,j]))) for j in range(2)]
    # Single family representatives fixed by development performance only.
    best_tree=max([k for k in ps if k.startswith('cat') and 'pc_' not in k],key=lambda k:metrics(y,ps[k])['score'])
    best_pc=max([k for k in ps if 'pc_' in k],key=lambda k:metrics(y,ps[k])['score'])
    best_physics=max([k for k in ps if 'physics' in k],key=lambda k:metrics(y,ps[k])['score'])
    best_smooth=max([k for k in ps if k in ['ridge','poly2','spline5','spline9','spline_physics','svr']],key=lambda k:metrics(y,ps[k])['score'])
    selection={'freeze_unix':time.time(),'recipe':recipe,'best_per_target':best,'best_tree':best_tree,'best_pc':best_pc,'best_physics':best_physics,'best_smooth':best_smooth,
      'oof_blend_selection_score':metrics(y,apply_blend(ps,recipe)),'oof_best_separate_selection_score':metrics(y,np.c_[ps[best[0]][:,0],ps[best[1]][:,1]]),'main_wall_seconds':time.perf_counter()-start}
    (BASE/'docs'/'FROZEN_SELECTION.json').write_text(json.dumps(selection,indent=2))
    print('FROZEN',json.dumps(selection),flush=True)
    print(pd.read_csv(BASE/'results'/'dev_summary.csv').head(12).to_string(index=False),flush=True)

if __name__=='__main__':main()
