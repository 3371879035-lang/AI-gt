import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,time,warnings
import numpy as np,pandas as pd,joblib
from sklearn.model_selection import StratifiedKFold
import run_experiment as ex
from addon import EXTRA,AddModel,dependencies
from models import CONFIG,DERIVED,Views,derived_predictions,choose_blend,apply_blend
from learnerclean import FEATURES,TARGETS
from v2io import metrics,export,sha
ex.Model=AddModel
BASE=ex.BASE
warnings.filterwarnings('ignore',message='X does not have valid feature names')

def readpred(tag):
 z=np.load(BASE/'results'/f'{tag}_oof.npz');return {k:z[k] for k in z.files if k!='indices'}

def predict_bundle(bundle,x):
 v=bundle['views'];A,info=v.all(x)
 ps={k:m.predict(x,v,A) for k,m in bundle['models'].items()}
 ps.update(derived_predictions(ps,info));return ps

def select(ps,y):
 ranked=sorted(ps,key=lambda k:metrics(y,ps[k])['score'],reverse=True)
 find=lambda cond:next(k for k in ranked if cond(k))
 rec=choose_blend(y,ps)
 best=[min(ps,key=lambda k:np.abs(ps[k][:,j]-y[:,j]).mean()) for j in range(2)]
 sel={'recipe':rec,'best_per_target':best,'best_tree':find(lambda k:k.startswith('cat') and 'pc_' not in k),
      'best_pc':find(lambda k:'pc_' in k),'best_physics':find(lambda k:'physics' in k),
      'best_smooth':find(lambda k:k in ['spline5','spline9','spline_physics','ridge','poly2','svr'] or 'res' in k),
      'best_neural':find(lambda k:k.startswith('mlp') or k=='attention_raw'),
      'frozen_unix':time.time(),'data_basis':'development OOF only; no confirmation or official feedback'}
 return sel

def derived_selection(ps,sel):
 p=ps.copy();p['selected_blend']=apply_blend(ps,sel['recipe'])
 p['selected_separate']=np.c_[ps[sel['best_per_target'][0]][:,0],ps[sel['best_per_target'][1]][:,1]]
 return p

def main():
 for _ in range(90):
    if (BASE/'docs'/'FROZEN_SELECTION.json').exists():break
    time.sleep(10)
 else:raise TimeoutError('Primary experiment did not finish')
 start=time.perf_counter();plan=json.loads((BASE/'docs'/'splits.json').read_text());dev=np.array(plan['development']);hold=np.array(plan['confirmation'])
 tr,te,a=ex.load();x=tr[FEATURES+['spout_no']];y=tr[TARGETS].to_numpy(float)
 (BASE/'docs'/'addendum_configs.json').write_text(json.dumps(EXTRA,indent=2))
 rr=ex.run_jobs([(f['fold'],np.array(f['train']),np.array(f['val']),list(EXTRA),42,'add') for f in plan['folds']])
 if any(r['failures'] for r in rr):raise RuntimeError('Addon failed')
 ap=ex.aggregate('add',dev);ps=readpred('dev');ps.update(ap)
 np.savez_compressed(BASE/'results'/'all_development_oof.npz',indices=dev,**ps)
 pd.DataFrame([dict(case=k,**metrics(y[dev],p)) for k,p in ps.items()]).sort_values('score',ascending=False).to_csv(BASE/'results'/'all_development_summary.csv',index=False)
 sel=select(ps,y[dev]);(BASE/'docs'/'FINAL_FROZEN_SELECTION.json').write_text(json.dumps(sel,indent=2))
 print('FINAL FROZEN',json.dumps(sel),flush=True)
 print(pd.read_csv(BASE/'results'/'all_development_summary.csv').head(12).to_string(index=False),flush=True)
 requested=set(sel['best_per_target'])|{n for r in sel['recipe'] for n in r}|{sel['best_tree'],sel['best_pc'],sel['best_physics'],sel['best_smooth'],'cat4_raw','median'}
 names=dependencies(requested)
 print('CONFIRMATION/REPEAT MODEL SET',names,flush=True)
 # New split and model seed, recipe frozen. Development repeat is not a new dataset.
 folds=list(StratifiedKFold(5,shuffle=True,random_state=2026092209).split(dev,tr.spout_no.iloc[dev]))
 jobs=[(f,dev[aa],dev[bb],names,137,'repeat') for f,(aa,bb) in enumerate(folds)]
 # Three-seed model ensemble is assessed as such on the protected confirmation set.
 jobs.extend((s,dev,hold,names,s,'confirm') for s in [42,137,271])
 rr=ex.run_jobs(jobs)
 if any(r['failures'] for r in rr):raise RuntimeError('Confirmation/repeat failed')
 rp=ex.aggregate('repeat',dev)
 for tag,arr,yy in [('development',ps,y[dev]),('repeat',rp,y[dev])]:
    pp=derived_selection(arr,sel)
    pd.DataFrame([dict(case=k,**metrics(yy,p)) for k,p in pp.items()]).sort_values('score',ascending=False).to_csv(BASE/'results'/f'{tag}_selected_scores.csv',index=False)
 cp={}
 for seed in [42,137,271]:
    z=np.load(BASE/'results'/f'confirm_f{seed}_pred.npz')
    for k in z.files:
      if k=='indices':continue
      cp.setdefault(k,[]).append(z[k])
 cp={k:np.mean(p,axis=0) for k,p in cp.items()};cp=derived_selection(cp,sel)
 np.savez_compressed(BASE/'results'/'confirmation_ensemble_pred.npz',indices=hold,**cp)
 scores=pd.DataFrame([dict(case=k,**metrics(y[hold],p)) for k,p in cp.items()]).sort_values('score',ascending=False)
 scores.to_csv(BASE/'results'/'confirmation_scores.csv',index=False)
 print('CONFIRMATION RESULTS\n'+scores.to_string(index=False),flush=True)
 # Confidence interval is conditional on chosen models/one already-studied dataset.
 rng=np.random.default_rng(220922);samples=rng.integers(0,len(hold),(3000,len(hold)))
 boot={}
 for cand in ['selected_blend','selected_separate',sel['best_pc'],sel['best_physics']]:
    diff=[]
    for idx in samples:
      diff.append(metrics(y[hold][idx],cp[cand][idx])['score']-metrics(y[hold][idx],cp['cat4_raw'][idx])['score'])
    boot[cand]={'baseline':'cat4_raw','observed_gain':metrics(y[hold],cp[cand])['score']-metrics(y[hold],cp['cat4_raw'])['score'],
       'conditional_bootstrap_95pct':np.quantile(diff,[.025,.975]).tolist()}
 (BASE/'results'/'confirmation_bootstrap.json').write_text(json.dumps(boot,indent=2))
 # Full train models: use the same 3 seeds as confirmed. Test inputs never fitted.
 xtest=te[FEATURES+['spout_no']];testpred={};fullrows=[]
 for seed in [42,137,271]:
    ss=time.perf_counter();v=Views().fit(x);A,inf=v.all(x);B,info=v.all(xtest);mm={};pp={}
    for k in names:
      t=time.perf_counter();m=AddModel(k,seed=seed).fit(x,y,v,A);pp[k]=m.predict(xtest,v,B);mm[k]=m
      fullrows.append({'seed':seed,'case':k,'fit_seconds':time.perf_counter()-t,'train_score':metrics(y,m.predict(x,v,A))['score']})
    pp.update(derived_predictions(pp,info))
    joblib.dump({'views':v,'models':mm,'train_indices':np.arange(len(tr)),'seed':seed,'source_sha':a['source_zip_sha256']},BASE/'models'/f'final_{seed}.joblib',compress=3)
    np.savez_compressed(BASE/'results'/f'test_seed{seed}.npz',**pp)
    for k,p in pp.items():testpred.setdefault(k,[]).append(p)
    print('FINAL SEED',seed,'seconds',round(time.perf_counter()-ss,2),flush=True)
 testpred={k:np.mean(p,axis=0) for k,p in testpred.items()};testpred=derived_selection(testpred,sel)
 np.savez_compressed(BASE/'results'/'test_all_candidates.npz',**testpred)
 # Transparent candidate variants, not an assertion of official improvement.
 packs={'01_主候选_自主集成':'selected_blend','02_单模型路线':sel['best_tree'],'03_预测编码路线':sel['best_pc'],'04_物理公式路线':sel['best_physics'],'05_分目标选择':'selected_separate'}
 exports={}
 for name,key in packs.items():
    d=BASE/'submission'/name;d.mkdir(parents=True,exist_ok=True)
    exports[name]={'case':key,**export(te.sample_id,testpred[key],d/'求放过_bf_tap_predict_round2.zip')}
 (BASE/'results'/'export_manifest.json').write_text(json.dumps(exports,ensure_ascii=False,indent=2))
 pd.DataFrame(fullrows).to_csv(BASE/'results'/'full_train.csv',index=False)
 (BASE/'results'/'FINISHED.json').write_text(json.dumps({'finish_unix':time.time(),'stage2_seconds':time.perf_counter()-start,'final_models_per_seed':names,'exports':exports},ensure_ascii=False,indent=2))
 print('ALL DONE',flush=True)

if __name__=='__main__':main()
