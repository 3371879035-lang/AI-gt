from __future__ import annotations
import argparse,hashlib,json,random,os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
WORKERS=10; THREADS=2; SCHEMA='cpu_residual_diagnosis_capsule_v2'; SEED=20261005; BOUND=.08; RIDGE=.25
# Distinct fit-only residual geometries. All 22 raw features are available; masks alter the structural basis.
MASKS=np.asarray([[1]*22,[2]*5+[1]*17,[1]*5+[2]*6+[1]*11,[1]*11+[2]*10+[1],[2,1,1,2,1,1,1,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[1,2,1,1,2,1,1,1,2,1,1,1,1,1,1,1,1,1,1,1,1,1],[1,1,2,1,1,1,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[2,2,1,1,1,2,1,1,1,1,1,1,1,1,1,1,2,1,1,1,1,1],[1,1,2,2,1,1,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,2,2,2]],dtype=float)
def hashes(): return {n:hashlib.sha256((Path(__file__).with_name(n)).read_bytes()).hexdigest() for n in ('runner.py','CAPSULE_MANIFEST.json')}
def load(path):
 z=np.load(path,allow_pickle=False); req={'schema','X_a','y_a','pa','X_b','y_b','pb','X_t','y_t','pt','X_v','pv','a_ids','b_ids','ti_ids','vi_ids'}
 if set(z.files)!=req or z['schema'].reshape(-1).tolist()!=[SCHEMA]: raise ValueError('capsule contract')
 if any(x in k.lower() for k in z.files for x in ('query_y','outer_y','test_y','label')): raise ValueError('forbidden label key')
 return {k:np.asarray(z[k]) for k in z.files}
def stats(X):
 med=np.nanmedian(X,0); mad=np.maximum(np.nanmedian(np.abs(X-med),0)*1.4826,1e-5); return med,mad
def fit_linear(X,y,p,Xq,pq,mask):
 med,mad=stats(X); z=np.nan_to_num((X-med)/mad); q=np.nan_to_num((Xq-med)/mad); w=np.asarray(mask); zz=z*w; qq=q*w; phi=np.c_[np.ones(len(zz)),zz,zz[:,::2]*zz[:,1::2]]; phq=np.c_[np.ones(len(qq)),qq,qq[:,::2]*qq[:,1::2]]; lp=np.log(np.maximum(p,1e-6)); lq=np.log(np.maximum(pq,1e-6)); r=np.log(np.maximum(y,1e-6))-lp; coef=np.zeros((phi.shape[1],2)); weights=np.ones(len(phi));
 for _ in range(3):
  A=phi*weights[:,None]; coef=np.linalg.solve(A.T@phi+RIDGE*np.eye(phi.shape[1]),A.T@r); err=r-phi@coef; weights=np.clip(0.05/np.maximum(np.mean(np.abs(err),axis=1),.05),.1,1.)
  raw=phq@coef; fitraw=phi@coef; radius=max(float(np.percentile(np.mean(np.abs(fitraw),1),75)),.02); trust=np.exp(-np.mean(np.abs(raw),1)/radius)[:,None]; corr=BOUND*np.tanh(raw)*trust; pred=np.exp(np.clip(lq+corr,-3,8)); return pred,{'med':med,'mad':mad,'coef':coef,'radius':radius,'mask':w,'train_rmse':np.sqrt(np.mean((r-fitraw)**2,0))}
def worker(arg):
 cid,cap,out=arg; mask=MASKS[cid]; pred,state=fit_linear(cap['X_a'],cap['y_a'],cap['pa'],cap['X_b'],cap['pb'],mask); den=np.maximum(np.abs(cap['y_b']).sum(0),1e-12); bp=np.abs(cap['pb']-cap['y_b']).sum(0)/den; cp=np.abs(pred-cap['y_b']).sum(0)/den; gain=bp-cp; q,state2=fit_linear(cap['X_t'],cap['y_t'],cap['pt'],cap['X_v'],cap['pv'],mask); Path(out).mkdir(parents=True,exist_ok=True); np.savez_compressed(Path(out)/'checkpoint.npz',**{k:np.asarray(v) for k,v in state2.items()},rng_state=np.asarray([SEED+cid])); np.save(Path(out)/'query_prediction.npy',q); return {'candidate_id':cid,'inner_base_wmape':bp.tolist(),'inner_candidate_wmape':cp.tolist(),'inner_gain':gain.tolist(),'outer_pred_path':str(Path(out)/'query_prediction.npy'),'state_path':str(Path(out)/'checkpoint.npz'),'train_rmse':state2['train_rmse'].tolist()}
def dry(path):
 c=load(path); return {'status':'DRY_CAPSULE_OK','schema':SCHEMA,'raw_features':22,'selection_rows':[len(c['X_a']),len(c['X_b'])],'outer_train_rows':len(c['X_t']),'outer_query_rows':len(c['X_v']),'workers':WORKERS,'threads_per_worker':THREADS,'effective_threads':20,'query_labels_loaded':False,'outer_labels_uploaded':False,'selection_parent_provenance':'selection_train_oof/selection_valid_pred only','wmape_denominator':'sum absolute truth in scorer'}
def run(path,out,segments=4):
 cap=load(path); out=Path(out); out.mkdir(parents=True,exist_ok=True); history=[]
 for seg in range(segments):
  jobs=[(i,cap,out/f'segment_{seg:02d}'/f'candidate_{i:02d}') for i in range(10)]
  with ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context('spawn')) as ex: rows=list(ex.map(worker,jobs))
  chosen=max(rows,key=lambda r:float(np.min(r['inner_gain']))); history.append({'segment':seg,'observations':rows,'selected_candidate_id':chosen['candidate_id'],'decision':'deepen' if seg<segments-1 and np.all(np.asarray(chosen['inner_gain'])>1e-6) else ('branch' if seg<segments-1 else 'stop')}); (out/f'segment_{seg:02d}.json').write_text(json.dumps(history[-1],indent=2),encoding='utf8')
 best=max(history,key=lambda h:float(np.min(next(r['inner_gain'] for r in h['observations'] if r['candidate_id']==h['selected_candidate_id'])))); row=next(r for r in best['observations'] if r['candidate_id']==best['selected_candidate_id']); q=np.load(row['outer_pred_path']); np.save(out/'query_prediction.npy',q); result={'schema':'cpu_residual_diagnosis_result_v2','status':'RESEARCH_ONLY_NO_OUTER_SCORE','history':history,'selected':row,'query_labels_loaded':False,'outer_labels_uploaded':False,'candidate_zip_created':False,'source_hashes':hashes(),'effective_threads':20,'mechanism':'same-FIT selection residual robust ridge with row trust shrinkage'}; (out/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf8'); return result
if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('--capsule',required=True); ap.add_argument('--out'); ap.add_argument('--run',action='store_true'); ap.add_argument('--segments',type=int,default=4); a=ap.parse_args(); print(json.dumps(dry(a.capsule),indent=2) if not a.run else run(a.capsule,a.out,a.segments))
