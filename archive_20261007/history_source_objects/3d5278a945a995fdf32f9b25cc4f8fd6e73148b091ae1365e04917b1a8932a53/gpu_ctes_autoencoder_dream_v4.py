from __future__ import annotations
"""GPU CTES/DPSR Dream search.

The policy searches a finite training-side latent process-state grammar.  Each
trial learns a fresh dual predictor from official fit rows only, receives the
fold-local E235 parent logs as identity/scale tokens, and is scored on held
rows by the parent process.  No test labels, official feedback, or external
weights enter the run.  Eight CUDA workers are used to keep the rented GPU
busy; each worker saves model/optimizer/RNG provenance.
"""
import hashlib, json, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import torch
from torch import nn

BASE=Path('/root/ctes_gpu_dream_v1')
DATA=BASE/'dataset.npz'; CAPS=BASE/'caps'
OUT=BASE/'runs'; SEED=20261005
WORKERS=8; STEPS=1400; GROUP=8; MAX_SEGMENTS=4
VIEWS={
 'material':([0,3,5,7,10,12,14,16,18,20],[1,2,4,6,8,9,11,13,15,17,19]),
 'energy':([0,3,5,7,12,16,18,19,20],[1,2,4,6,8,9,10,11,13,14,15,17]),
 'earlylate':(list(range(0,11)),list(range(11,21))),
 'process':([0,3,5,7,10,12,14,16,18],[1,2,4,6,8,9,11,13,15,17,19,20]),
}
ARCHES=[{'view':v,'rank':r,'merge':m,'head':h,'interaction':i}
        for v in VIEWS for r in (4,8) for m in ('shared','split')
        for h in ('gated','attention') for i in ('none','product')]

def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
SOURCE_SHA=sha(__file__); DATA_SHA=sha(DATA)

def wmape(p,y):
 p=np.asarray(p); y=np.asarray(y)
 return np.abs(p-y).sum(0)/np.maximum(np.abs(y).sum(0),1e-12)

def featurize(x, parent, fit_x, spec):
 x=np.asarray(x,np.float32); fit_x=np.asarray(fit_x,np.float32)
 body=x[:,:21]; base=fit_x[:,:21]
 med=np.median(base,0,keepdims=True); mad=np.median(np.abs(base-med),0,keepdims=True)
 z=np.clip(np.nan_to_num((body-med)/np.maximum(1.4826*mad,1e-4)),-8,8)
 aidx,bidx=VIEWS[spec['view']]; za=z[:,aidx]; zb=z[:,bidx]
 # fit-only cross-view process state: low-rank SVD loadings, no labels.
 aa=za-np.mean(za,0,keepdims=True); bb=zb-np.mean(zb,0,keepdims=True)
 cc=aa.T@bb/max(len(aa)-1,1); u,s,vh=np.linalg.svd(cc,full_matrices=False)
 r=min(int(spec['rank']),u.shape[1]); u=u[:,:r]; v=vh.T[:,:r]
 state=np.c_[za@u,zb@v,(za@u)*(zb@v) if spec['interaction']=='product' else za@u-zb@v]
 pl=np.log(np.maximum(np.asarray(parent,np.float32),1e-5))
 return np.c_[z,state,pl].astype(np.float32)

class CTESNet(nn.Module):
 def __init__(self,dim,spec):
  super().__init__(); h=128; self.spec=spec
  self.inp=nn.Sequential(nn.Linear(dim,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
  self.latent=nn.Linear(h,spec['rank'])
  self.reconstruct=nn.Linear(spec['rank'],dim)
  if spec['merge']=='shared': self.merge=nn.Sequential(nn.Linear(h,h),nn.SiLU()); self.split=None
  else: self.merge=None; self.split=nn.ModuleList([nn.Sequential(nn.Linear(h,h),nn.SiLU()),nn.Sequential(nn.Linear(h,h),nn.SiLU())])
  if spec['head']=='gated': self.gate=nn.Sequential(nn.Linear(h,h),nn.Sigmoid())
  else: self.gate=None
  self.head=nn.ModuleList([nn.Linear(h,1),nn.Linear(h,1)])
  self.conf=nn.ModuleList([nn.Linear(h,1),nn.Linear(h,1)])
  for m in self.head:
   nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
  for m in self.conf:
   nn.init.zeros_(m.weight); nn.init.constant_(m.bias,-2.0)
 def forward(self,x):
  q=self.inp(x); z=self.latent(q); recon=self.reconstruct(z)
  if self.gate is not None: q=q*self.gate(q)
  if self.merge is not None:
   q=self.merge(q); return torch.cat([self.head[0](q),self.head[1](q)],1),torch.cat([self.conf[0](q),self.conf[1](q)],1),z,recon
  qs=[self.split[i](q) for i in range(2)]
  return torch.cat([self.head[i](qs[i]) for i in range(2)],1),torch.cat([self.conf[i](qs[i]) for i in range(2)],1),z,recon

def train_trial(args):
 spec,xtr,ytr,ptr,xq,pq,seed,steps,job=args
 torch.set_num_threads(1); np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 a=featurize(xtr,ptr,xtr,spec); b=featurize(xq,pq,xtr,spec)
 model=CTESNet(a.shape[1],spec).to(device); opt=torch.optim.AdamW(model.parameters(),lr=0.0015,weight_decay=0.001)
 ta=torch.as_tensor(a,device=device); tb=torch.as_tensor(b,device=device)
 parent_tr=torch.as_tensor(np.log(np.maximum(ptr,1e-5)),dtype=torch.float32,device=device)
 parent_q=torch.as_tensor(np.log(np.maximum(pq,1e-5)),dtype=torch.float32,device=device)
 ty=torch.as_tensor(np.log(np.maximum(ytr,1e-5)),dtype=torch.float32,device=device)-parent_tr
 curve=[]
 for step in range(int(steps)):
  opt.zero_grad(set_to_none=True); raw,glog,z,recon=model(ta); corr=0.03*torch.tanh(raw)*torch.sigmoid(glog); loss=torch.nn.functional.smooth_l1_loss(corr,ty)+0.02*(corr.square().mean())+0.0005*torch.sigmoid(glog).mean()+0.08*torch.nn.functional.mse_loss(recon,ta); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),3.0); opt.step()
  if step in (0,int(steps)//2,int(steps)-1): curve.append({'step':step,'loss':float(loss.detach().cpu())})
 with torch.inference_mode():
  raw,glog,_,_=model(tb); pred=torch.exp(torch.clamp(parent_q+0.03*torch.tanh(raw)*torch.sigmoid(glog),-2,8)).detach().cpu().numpy()
 d=Path(job); d.mkdir(parents=True,exist_ok=True)
 torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'spec':spec,'seed':seed,'steps':steps,'curve':curve,'source_sha256':SOURCE_SHA,'data_sha256':DATA_SHA},d/'checkpoint.pt')
 np.save(d/'prediction.npy',pred)
 (d/'MANIFEST.json').write_text(json.dumps({'schema':'ctes_gpu_trial_v1','spec':spec,'seed':seed,'steps':steps,'fit_rows':len(xtr),'query_rows':len(xq),'device':str(device),'source_sha256':SOURCE_SHA,'data_sha256':DATA_SHA,'prediction_sha256':hashlib.sha256(pred.tobytes()).hexdigest()},indent=2),encoding='utf-8')
 return {'pred':pred,'spec':spec,'job':str(d),'curve':curve}

def split3(ids,seed):
 ids=np.asarray(ids,int).copy(); np.random.default_rng(seed).shuffle(ids); return np.array_split(ids,3)

def run_dev(dev,X,Y,cap,run):
 # a/pa is parent selection-training set, b/pb is inner held set.
 aidx,bidx,pa,pb=cap['a'],cap['b'],cap['pa'],cap['pb']; parts=split3(np.arange(len(aidx)),SEED+dev)
 logits=torch.zeros(len(ARCHES),requires_grad=True); pol=torch.optim.Adam([logits],lr=.12); tried=set(); fails=0; timeline=[]; best=None
 ctx=get_context('spawn')
 with ProcessPoolExecutor(max_workers=WORKERS,mp_context=ctx) as pool:
  for seg in range(MAX_SEGMENTS):
   available=[i for i in range(len(ARCHES)) if i not in tried]
   if len(available)<GROUP: break
   g=torch.Generator().manual_seed(SEED+dev*1000+seg); chosen=torch.multinomial(torch.softmax(logits.detach()[available],0),GROUP,replacement=False,generator=g).tolist(); chosen=[available[i] for i in chosen]; tried.update(chosen)
   tasks=[]
   for slot,ai in enumerate(chosen):
    tr=np.concatenate([parts[j] for j in range(3) if j!=2]); va=parts[2]
    # rotate held partition by segment, ensuring each graph sees OOF rows.
    hold=parts[seg%3]; tr=np.concatenate([parts[j] for j in range(3) if j!=seg%3])
    tasks.append((ARCHES[ai],X[aidx[tr]],Y[aidx[tr]],pa[tr],X[aidx[hold]],pa[hold],SEED+dev*10000+seg*100+slot,STEPS,run/f'dev{dev}'/f'segment_{seg:02d}'/f'arch_{ai:02d}'))
   outs=list(pool.map(train_trial,tasks)); rows=[]; rewards=[]
   hold=parts[seg%3]
   for ai,o in zip(chosen,outs):
    gain=wmape(pa[hold],Y[aidx[hold]])-wmape(o['pred'],Y[aidx[hold]])
    reward=float(np.min(gain)+.25*np.mean(gain)); row={'arch_id':ai,'spec':ARCHES[ai],'inner_gain':gain.tolist(),'reward':reward,'job':o['job']}; rows.append(row); rewards.append(reward)
    if best is None or reward>best['reward']: best=row
   rr=torch.tensor(rewards); adv=(rr-rr.mean())/(rr.std(unbiased=False)+1e-7); lp=torch.log_softmax(logits,0)[torch.tensor(chosen)]; loss=-(lp*adv.detach()).mean()-.003*torch.distributions.Categorical(logits=logits).entropy(); pol.zero_grad(); loss.backward(); pol.step()
   dual=any(np.all(np.asarray(r['inner_gain'])>1e-6) for r in rows)
   if dual: fails=0; decision='deepen'
   else: fails+=1; decision='branch' if fails<4 else 'stop'
   rec={'segment':seg,'chosen':chosen,'trials':rows,'decision':decision,'failed_segments':fails,'policy_loss':float(loss.detach()),'policy_logits_sha256':hashlib.sha256(logits.detach().numpy().tobytes()).hexdigest()}; timeline.append(rec); (run/f'dev{dev}'/f'segment_{seg:02d}.json').write_text(json.dumps(rec,indent=2),encoding='utf-8')
   if decision=='stop': break
 if best is None: return {'dev':dev,'status':'NO_GRAPH'}
 # Freeze selected graph; train from scratch on full outer-train and score outer-valid.
 spec=best['spec']; tasks=[]
 for j in range(4): tasks.append((spec,X[cap['ti']],Y[cap['ti']],cap['pt'],X[cap['vi']],cap['pv'],SEED+70000+dev*100+j,STEPS,run/f'dev{dev}'/'outer'/f'rep_{j:02d}'))
 with ProcessPoolExecutor(max_workers=WORKERS,mp_context=ctx) as pool: preds=[q['pred'] for q in pool.map(train_trial,tasks)]
 cand=np.mean(preds,0); base=wmape(cap['pv'],Y[cap['vi']]); out=wmape(cand,Y[cap['vi']]); gain=base-out
 return {'dev':dev,'status':'COMPLETED','selected':best,'outer_parent_wmape':base.tolist(),'outer_candidate_wmape':out.tolist(),'outer_gain':gain.tolist(),'both_positive':bool(np.all(gain>1e-6)),'segments':len(timeline),'failed_segments':fails,'e235_parent_maxdiff':float(cap['maxdiff'][0]),'e235_retrain_parent_maxdiff':float(cap['retrain_maxdiff'][0])}

def main():
 global SOURCE_SHA,DATA_SHA
 OUT.mkdir(parents=True,exist_ok=True); run=OUT/(time.strftime('run_%Y%m%d_%H%M%S')); run.mkdir(parents=True)
 z=np.load(DATA,allow_pickle=False); X=z['X'].astype(np.float32); Y=z['y'].astype(np.float32); freeze={'schema':'ctes_gpu_autoencoder_dream_freeze_v4','source_sha256':SOURCE_SHA,'data_sha256':DATA_SHA,'workers':WORKERS,'cuda_workers':WORKERS,'steps':STEPS,'grammar_size':len(ARCHES),'bounded_log_correction':0.03,'learned_confidence_gate':True,'self_supervised_process_reconstruction':True,'identity_initialized':True,'official_feedback_used':False,'test_labels_used':False,'external_pretrained_used':False,'nested_oof_parent_relative':True,'candidate_zip_created':False}; (run/'FREEZE.json').write_text(json.dumps(freeze,indent=2),encoding='utf-8')
 caps={}
 for d in range(3):
  q=np.load(CAPS/f'dev{d}.npz',allow_pickle=False); caps[d]={k:q[k] for k in q.files}
 results=[run_dev(d,X,Y,caps[d],run) for d in range(3)]
 passed=all(r.get('both_positive',False) for r in results); out={'schema':'ctes_gpu_dream_result_v1','status':'COMPLETED_DUAL_GATE' if passed else 'COMPLETED_RESEARCH_ONLY_NO_GATE','results':results,'all_three_dual_positive':passed,'candidate_zip_created':False,'official_score':None,'source_sha256':SOURCE_SHA,'data_sha256':DATA_SHA,'reflection_required':True}; (run/'RESULT.json').write_text(json.dumps(out,indent=2),encoding='utf-8'); print(json.dumps({'status':out['status'],'run':str(run),'outer_gain':[r.get('outer_gain') for r in results]},indent=2),flush=True)

if __name__=='__main__': main()
