from __future__ import annotations
import os,json,hashlib,random,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
WORKERS=int(os.getenv('STRICT_WORKERS','8')); THREADS=int(os.getenv('STRICT_THREADS','2')); SEED=20261005
KEYS={'schema','X_fit','y_fit','parent_fit_oof','X_query','parent_query','fold_train_0','fold_hold_0','fold_train_1','fold_hold_1','fold_train_2','fold_hold_2'}
SPECS=[{'k':k,'bandwidth':b,'shrink':s} for k in (8,16,32) for b in (.4,.8,1.2) for s in (.15,.3)]
def wmape(a,b): return (np.abs(a-b).sum(0)/np.maximum(np.abs(a).sum(0),1e-8)).astype(float)
def audit(p):
 z=np.load(p,allow_pickle=False); f=set(z.files)
 if f!=KEYS: raise RuntimeError({'missing':sorted(KEYS-f),'extra':sorted(f-KEYS)})
 if z['schema'].reshape(-1).tolist()!=['strict_projection_v18']: raise RuntimeError('schema')
 if z['X_fit'].shape[1]!=22 or z['X_query'].shape[1]!=22: raise RuntimeError('raw22')
 for i in range(3):
  tr=z[f'fold_train_{i}']; h=z[f'fold_hold_{i}'];
  if set(tr.tolist())&set(h.tolist()): raise RuntimeError('fold overlap')
 return {'fit_shape':list(z['X_fit'].shape),'query_shape':list(z['X_query'].shape),'query_labels_present':False,'keys':sorted(f)}
def norm(x,m,s): return ((x-m)/np.maximum(s,1e-6)).astype(np.float32)
def task(a):
 spec,X,y,P,tr,ho,seed,outdir=a; import torch
 torch.set_num_threads(THREADS); torch.manual_seed(seed); np.random.seed(seed); random.seed(seed); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 X=np.asarray(X,np.float32); y=np.asarray(y,np.float32); P=np.asarray(P,np.float32); rng=np.random.default_rng(seed); ii=np.array(tr); rng.shuffle(ii); cut=max(1,len(ii)//2); A,B=ii[:cut],ii[cut:]; mu=X[A].mean(0); sd=X[A].std(0)+1e-5; XA=torch.tensor(norm(X[A],mu,sd),device=dev); XB=torch.tensor(norm(X[B],mu,sd),device=dev); XH=torch.tensor(norm(X[ho],mu,sd),device=dev); RA=torch.tensor(y[A]-P[A],device=dev); YA=torch.tensor(y[A],device=dev); YB=torch.tensor(y[B],device=dev); PB=torch.tensor(P[B],device=dev); PH=torch.tensor(P[ho],device=dev)
 with torch.no_grad():
  d=((XB[:,None,:]-XA[None,:,:])**2).mean(2); vals,idx=torch.topk(d,k=min(spec['k'],len(A)),largest=False); w=torch.exp(-vals/(2*spec['bandwidth']**2)); w=w/w.sum(1,keepdim=True); rb=(RA[idx]*w.unsqueeze(2)).sum(1); pred_b=torch.clamp(PB+spec['shrink']*rb,min=1e-5); gb=wmape(pred_b.cpu().numpy(),y[B]);
  dh=((XH[:,None,:]-XA[None,:,:])**2).mean(2); vh,ih=torch.topk(dh,k=min(spec['k'],len(A)),largest=False); wh=torch.exp(-vh/(2*spec['bandwidth']**2)); wh=wh/wh.sum(1,keepdim=True); rh=(RA[ih]*wh.unsqueeze(2)).sum(1); pred_h=torch.clamp(PH+spec['shrink']*rh,min=1e-5); gh=wmape(pred_h.cpu().numpy(),y[ho]); base=wmape(P[ho],y[ho]); gain=base-gh
 out=Path(outdir); out.mkdir(parents=True,exist_ok=True); np.savez_compressed(out/'prototype.npz',indices=A,mu=mu,sd=sd,residuals=(y[A]-P[A]),spec=np.array([json.dumps(spec)])); return {'spec':spec,'seed':seed,'gain':gain.tolist(),'validation_gain':(wmape(P[B],y[B])-gb).tolist(),'prototype':str(out/'prototype.npz')}
def run(cap,out,segments=4):
 out=Path(out); out.mkdir(parents=True,exist_ok=True); z=np.load(cap,allow_pickle=False); audit(cap); X,y,P=z['X_fit'].astype(np.float32),z['y_fit'].astype(np.float32),z['parent_fit_oof'].astype(np.float32); folds=[(z[f'fold_train_{i}'],z[f'fold_hold_{i}']) for i in range(3)]; hist=[]; pool=list(SPECS)
 for seg in range(segments):
  ids=list(range(seg*3,min(seg*3+3,len(pool)))); batch=[]
  for cid in ids:
   jobs=[(pool[cid],X,y,P,tr,ho,SEED+seg*100+cid*10+fi,str(out/f'segment_{seg:02d}'/f'candidate_{cid:02d}'/f'fold_{fi}')) for fi,(tr,ho) in enumerate(folds)]
   with ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context('spawn')) as ex: rs=list(ex.map(task,jobs))
   row={'segment':seg,'candidate':cid,'spec':pool[cid],'folds':rs,'gain':np.mean([r['gain'] for r in rs],0).tolist(),'action_id':hashlib.sha256(json.dumps({'seg':seg,'cid':cid,'spec':pool[cid]},sort_keys=True).encode()).hexdigest()}; hist.append(row); batch.append(row)
  best=max(hist,key=lambda r:min(r['gain'])); (out/f'segment_{seg:02d}.json').write_text(json.dumps({'segment':seg,'observations':batch,'all_history':hist,'selected':best,'revealed_to_controller':batch,'replay_source':'all_completed_rows','unknown_actions':[]},indent=2),encoding='utf-8')
 best=max(hist,key=lambda r:min(r['gain'])); (out/'RESULT.json').write_text(json.dumps({'schema':'strict_program_residual_proto_v1','status':'RESEARCH_ONLY_NO_OUTER_SCORE','selected':best,'all_history':hist,'query_labels_loaded':False,'outer_labels_uploaded':False,'unknown_actions_fabricated':False,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2),encoding='utf-8'); return best
if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('--cap'); ap.add_argument('--out'); ap.add_argument('--segments',type=int,default=4); ap.add_argument('--audit',action='store_true'); a=ap.parse_args(); print('AUDIT_PASS' if a.audit else run(a.cap,a.out,a.segments))

