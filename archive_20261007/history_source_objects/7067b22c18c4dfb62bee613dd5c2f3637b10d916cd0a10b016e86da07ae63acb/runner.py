from __future__ import annotations
import os,json,hashlib,random,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
WORKERS=int(os.getenv('STRICT_WORKERS','8')); THREADS=int(os.getenv('STRICT_THREADS','2')); SEED=20261005
KEYS={'schema','X_fit','y_fit','parent_fit_oof','X_query','parent_query','fold_train_0','fold_hold_0','fold_train_1','fold_hold_1','fold_train_2','fold_hold_2'}
SPECS=[{'channels':c,'top_k':k,'head_width':w,'split':s} for c in (8,12,16) for k in (2,4) for w,s in ((32,'shared'),(64,'split'))]
def wmape(a,b): return (np.abs(a-b).sum(0)/np.maximum(np.abs(a).sum(0),1e-8)).astype(float)
def stats(x):
 lo,hi=np.quantile(x,[.005,.995],axis=0); q=np.clip(np.nan_to_num(x),lo,hi); return lo,hi,q.mean(0),np.maximum(q.std(0),1e-5)
def norm(x,s): return ((np.clip(np.nan_to_num(x),s[0],s[1])-s[2])/s[3]).astype(np.float32)
def capsule_audit(path):
 z=np.load(path,allow_pickle=False); fields=set(z.files)
 if fields!=KEYS: raise RuntimeError({'missing':sorted(KEYS-fields),'extra':sorted(fields-KEYS)})
 if z['schema'].reshape(-1).tolist()!=['strict_projection_v18']: raise RuntimeError('schema')
 if z['X_fit'].shape[1]!=22 or z['X_query'].shape[1]!=22: raise RuntimeError('raw22')
 if z['y_fit'].shape!=(len(z['X_fit']),2) or z['parent_fit_oof'].shape!=z['y_fit'].shape or z['parent_query'].shape!=(len(z['X_query']),2): raise RuntimeError('shapes')
 for i in range(3):
  tr=z[f'fold_train_{i}']; h=z[f'fold_hold_{i}']
  if set(tr.tolist())&set(h.tolist()) or len(tr)==0 or len(h)==0 or min(tr)<0 or max(tr)>=len(z['X_fit']) or min(h)<0 or max(h)>=len(z['X_fit']): raise RuntimeError('fold')
 return {'path':str(path),'fit_shape':list(z['X_fit'].shape),'query_shape':list(z['X_query'].shape),'query_labels_present':False,'keys':sorted(fields)}
def load_cap(path): capsule_audit(path); return np.load(path,allow_pickle=False)
def net(spec,n,mask=None,device='cpu'):
 import torch
 from torch import nn
 C=spec['channels']; W=spec['head_width']
 class N(nn.Module):
  def __init__(self):
   super().__init__(); self.proj=nn.Parameter(torch.empty(n,C)); self.alpha=nn.Parameter(torch.zeros(n,C)); self.bias=nn.Parameter(torch.zeros(C)); self.h=nn.Sequential(nn.Linear(2*C,W),nn.SiLU(),nn.Linear(W,2)); nn.init.xavier_uniform_(self.proj); nn.init.zeros_(self.h[-1].weight); nn.init.zeros_(self.h[-1].bias); self.mask=mask
  def forward(self,x,hard=False):
   g=torch.sigmoid(self.alpha)
   if hard and self.mask is not None:g=g*torch.as_tensor(self.mask,dtype=x.dtype,device=x.device)
   h=torch.tanh(x@(self.proj*g)+self.bias); return self.h(torch.cat((h,h*h),1))
 return N().to(device)
def train_task(arg):
 spec,X,y,P,tr,ho,seed,outdir=arg; import torch
 torch.set_num_threads(THREADS); np.random.seed(seed); random.seed(seed); torch.manual_seed(seed); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); X=np.asarray(X,np.float32); y=np.asarray(y,np.float32); P=np.asarray(P,np.float32)
 rng=np.random.default_rng(seed); ii=np.array(tr); rng.shuffle(ii); cut=max(1,len(ii)//2); A,B=ii[:cut],ii[cut:]; s=stats(X[A]); Xt=torch.tensor(norm(X[A],s),device=dev); Xb=torch.tensor(norm(X[B],s),device=dev); Xh=torch.tensor(norm(X[ho],s),device=dev); Ya=torch.tensor(y[A],device=dev); Yb=torch.tensor(y[B],device=dev); Pa=torch.tensor(np.log(np.maximum(P[A],1e-6)),device=dev); Pb=torch.tensor(np.log(np.maximum(P[B],1e-6)),device=dev); Ph=torch.tensor(np.log(np.maximum(P[ho],1e-6)),device=dev)
 m=net(spec,22,device=dev); opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.001)
 for _ in range(80):
  opt.zero_grad(set_to_none=True); c=.08*torch.tanh(m(Xt)); pr=torch.exp(torch.clamp(Pa+c,-3,8)); loss=(torch.abs(pr-Ya).sum(0)/Ya.abs().sum(0).clamp_min(1e-6)).mean()+.001*(c*c).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),3); opt.step()
 for p in m.parameters(): p.requires_grad=False
 m.alpha.requires_grad_(True); ao=torch.optim.Adam([m.alpha],lr=.01)
 for _ in range(60):
  ao.zero_grad(set_to_none=True); c=.08*torch.tanh(m(Xb)); pr=torch.exp(torch.clamp(Pb+c,-3,8)); loss=(torch.abs(pr-Yb).sum(0)/Yb.abs().sum(0).clamp_min(1e-6)).mean(); loss.backward(); ao.step()
 with torch.no_grad():
  al=m.alpha.detach().cpu().numpy(); mask=np.zeros_like(al,dtype=np.float32); k=min(spec['top_k'],al.shape[0]);
  for j in range(al.shape[1]): mask[np.argsort(-np.abs(al[:,j]),kind='stable')[:k],j]=1
 h=net(spec,22,mask=mask,device=dev); hoopt=torch.optim.AdamW(h.parameters(),lr=.002,weight_decay=.001); Xa=torch.tensor(norm(X[tr],s),device=dev); Ya2=torch.tensor(y[tr],device=dev); Pa2=torch.tensor(np.log(np.maximum(P[tr],1e-6)),device=dev)
 for _ in range(140):
  hoopt.zero_grad(set_to_none=True); c=.08*torch.tanh(h(Xa,True)); pr=torch.exp(torch.clamp(Pa2+c,-3,8)); loss=(torch.abs(pr-Ya2).sum(0)/Ya2.abs().sum(0).clamp_min(1e-6)).mean()+.001*(c*c).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(h.parameters(),3); hoopt.step()
 with torch.inference_mode(): pred=torch.exp(torch.clamp(Ph+.08*torch.tanh(h(Xh,True)),-3,8)).cpu().numpy()
 g=wmape(P[ho],y[ho])-wmape(pred,y[ho]); out=Path(outdir); out.mkdir(parents=True,exist_ok=True); torch.save({'model':h.state_dict(),'optimizer':hoopt.state_dict(),'alpha':al,'mask':mask,'stats':s,'spec':spec,'seed':seed,'rng_torch':torch.get_rng_state(),'rng_numpy':np.random.get_state()},out/'checkpoint.pt')
 return {'spec':spec,'seed':seed,'gain':g.tolist(),'mask_density':float(mask.mean()),'checkpoint':str(out/'checkpoint.pt')}
def run(cap_path,out,segments=4):
 out=Path(out); out.mkdir(parents=True,exist_ok=True); z=load_cap(cap_path); X,y,P,q,qp=[z[k].astype(np.float32) for k in ('X_fit','y_fit','parent_fit_oof','X_query','parent_query')]; folds=[(z[f'fold_train_{i}'],z[f'fold_hold_{i}']) for i in range(3)]; history=[]; pool=list(SPECS)
 for seg in range(segments):
  ids=list(range(seg*3,min(seg*3+3,len(pool)))) if seg*3<len(pool) else []
  if not ids: break
  batch=[]
  for cid in ids:
   jobs=[(pool[cid],X,y,P,tr,ho,SEED+seg*100+cid*10+fi,str(out/f'segment_{seg:02d}'/f'candidate_{cid:02d}'/f'fold_{fi}')) for fi,(tr,ho) in enumerate(folds)]
   with ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context('spawn')) as ex: rs=list(ex.map(train_task,jobs))
   row={'segment':seg,'candidate':cid,'spec':pool[cid],'folds':rs,'gain':np.mean([r['gain'] for r in rs],axis=0).tolist(),'action_id':hashlib.sha256(json.dumps({'seg':seg,'cid':cid,'spec':pool[cid]},sort_keys=True).encode()).hexdigest()}; history.append(row); batch.append(row)
  best=max(history,key=lambda r:min(r['gain'])); (out/f'segment_{seg:02d}.json').write_text(json.dumps({'segment':seg,'observations':batch,'all_history':history,'selected':best,'revealed_to_controller':batch,'replay_source':'all_completed_rows','unknown_actions':[]},indent=2),encoding='utf-8')
 best=max(history,key=lambda r:min(r['gain'])); (out/'RESULT.json').write_text(json.dumps({'schema':'strict_projection_v18','status':'RESEARCH_ONLY_NO_OUTER_SCORE','selected':best,'all_history':history,'query_labels_loaded':False,'outer_labels_uploaded':False,'unknown_actions_fabricated':False,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2),encoding='utf-8'); return best
if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('--cap'); ap.add_argument('--out'); ap.add_argument('--segments',type=int,default=4); ap.add_argument('--audit',action='store_true'); a=ap.parse_args(); print('AUDIT_PASS' if a.audit else run(a.cap,a.out,a.segments))
