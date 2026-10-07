from __future__ import annotations
"""GPU Dream search over fit-local process expert tokens.

Thirteen small process experts are trained only on the supplied fit rows.  A
held partition receives their predictions as OOF tokens.  A finite gated or
attention dual head then searches how to combine the tokens with the sealed
E235 parent anchor.  The worker contract keeps outer labels in the scorer.
"""
import hashlib,json,os,random,time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np, torch
from torch import nn
BASE=Path('/root/ctes_gpu_dream_v1'); DATA=BASE/'dataset.npz'; CAPS=BASE/'caps'; OUT=BASE/'runs'; SEED=20261005
WORKERS=8; EXPERT_STEPS=360; HEAD_STEPS=1600; GROUP=4; MAX_SEG=4
GROUPS=[[0,3,5],[1,2,4],[6,7,8],[9,10,11],[12,13,14],[15,16,17],[18,19,20],[0,5,10,15,20],[1,6,11,16],[2,7,12,17],[3,8,13,18],[4,9,14,19],list(range(21))]
ARCHES=[{'pool':p,'dim':d,'merge':m,'interaction':i} for p in ('gated','attention') for d in (8,16) for m in ('shared','split') for i in ('none','product')]
def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
SOURCE_SHA=sha(__file__); DATA_SHA=sha(DATA)
def wmape(p,y):return np.abs(np.asarray(p)-y).sum(0)/np.maximum(np.abs(y).sum(0),1e-12)
def expert_tokens(xtr,ytr,xq,seed,job):
 torch.set_num_threads(1); np.random.seed(seed); random.seed(seed); torch.manual_seed(seed); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 xtr=np.asarray(xtr,np.float32); xq=np.asarray(xq,np.float32); med=np.median(xtr[:,:21],0); scale=np.maximum(1.4826*np.median(np.abs(xtr[:,:21]-med),0),1e-4); ztr=np.clip((xtr[:,:21]-med)/scale,-8,8); zq=np.clip((xq[:,:21]-med)/scale,-8,8)
 nets=nn.ModuleList([nn.Sequential(nn.Linear(len(g),32),nn.SiLU(),nn.Linear(32,1)) for g in GROUPS]).to(dev); opt=torch.optim.AdamW(nets.parameters(),lr=.002,weight_decay=.002); tx=torch.as_tensor(ztr,device=dev); tq=torch.as_tensor(zq,device=dev); ty=torch.as_tensor(np.log(np.maximum(ytr[:,1],1e-5)),dtype=torch.float32,device=dev)
 for _ in range(EXPERT_STEPS):
  opt.zero_grad(set_to_none=True); pred=torch.cat([nets[k](tx[:,g]) for k,g in enumerate(GROUPS)],1); loss=((pred-ty[:,None])**2).mean()+.002*(pred.mean(0)**2).mean(); loss.backward(); nn.utils.clip_grad_norm_(nets.parameters(),3.0); opt.step()
 with torch.inference_mode(): out=torch.cat([nets[k](tq[:,g]) for k,g in enumerate(GROUPS)],1).cpu().numpy()
 d=Path(job); d.mkdir(parents=True,exist_ok=True); torch.save({'state':nets.state_dict(),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'groups':GROUPS,'seed':seed,'steps':EXPERT_STEPS,'source_sha256':SOURCE_SHA,'data_sha256':DATA_SHA},d/'experts.pt'); np.save(d/'tokens.npy',out); (d/'MANIFEST.json').write_text(json.dumps({'schema':'process_expert_tokens_v5','fit_rows':len(xtr),'query_rows':len(xq),'query_labels_used':False,'source_sha256':SOURCE_SHA,'data_sha256':DATA_SHA,'token_sha256':hashlib.sha256(out.tobytes()).hexdigest()},indent=2))
 return out
class Head(nn.Module):
 def __init__(self,d,spec):
  super().__init__(); self.spec=spec; h=64; self.proj=nn.Linear(1,spec['dim']); self.typ=nn.Embedding(15,spec['dim']); self.q=nn.Parameter(torch.zeros(2,spec['dim']))
  if spec['pool']=='attention': self.att=nn.MultiheadAttention(spec['dim'],1,batch_first=True); self.gate=None
  else:self.att=None; self.gate=nn.Sequential(nn.Linear(spec['dim'],spec['dim']),nn.Sigmoid())
  if spec['merge']=='shared': self.tr=nn.Sequential(nn.Linear(spec['dim'],h),nn.SiLU(),nn.Linear(h,h),nn.SiLU()); self.s=None
  else:self.tr=None; self.s=nn.ModuleList([nn.Sequential(nn.Linear(spec['dim'],h),nn.SiLU(),nn.Linear(h,h),nn.SiLU()) for _ in range(2)])
  self.out=nn.ModuleList([nn.Linear(h,1),nn.Linear(h,1)]); self.conf=nn.ModuleList([nn.Linear(h,1),nn.Linear(h,1)])
  for m in list(self.out)+list(self.conf): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
 def forward(self,t):
  h=self.proj(t[...,None])+self.typ(torch.arange(t.shape[1],device=t.device))[None]; q=self.q[None].expand(t.shape[0],-1,-1)
  if self.att is not None:q,_=self.att(q,h,h,need_weights=False)
  else:q=q+(h*self.gate(h)).mean(1,keepdim=True)
  if self.tr is not None:z=self.tr(q); return torch.cat([self.out[i](z[:,i]) for i in range(2)],1),torch.cat([self.conf[i](z[:,i]) for i in range(2)],1)
  z=[self.s[i](q[:,i]) for i in range(2)]; return torch.cat([self.out[i](z[i]) for i in range(2)],1),torch.cat([self.conf[i](z[i]) for i in range(2)],1)
def head_trial(args):
 spec,t_train,y_train,parent_train,t_query,parent_query,seed,steps,job=args; torch.set_num_threads(1); np.random.seed(seed); random.seed(seed); torch.manual_seed(seed); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); t_train=torch.as_tensor(t_train,dtype=torch.float32,device=dev); y_train=torch.as_tensor(np.log(np.maximum(y_train,1e-5)),dtype=torch.float32,device=dev); parent_train=torch.as_tensor(np.log(np.maximum(parent_train,1e-5)),dtype=torch.float32,device=dev); t_query=torch.as_tensor(t_query,dtype=torch.float32,device=dev); parent_query=torch.as_tensor(np.log(np.maximum(parent_query,1e-5)),dtype=torch.float32,device=dev); m=Head(t_train.shape[1],spec).to(dev); o=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.001); tar=y_train-parent_train
 for _ in range(steps):
  o.zero_grad(set_to_none=True); raw,g=m(t_train); c=.025*torch.tanh(raw)*torch.sigmoid(g); loss=torch.nn.functional.smooth_l1_loss(c,tar)+.02*c.square().mean()+.0005*torch.sigmoid(g).mean(); loss.backward();nn.utils.clip_grad_norm_(m.parameters(),3);o.step()
 with torch.inference_mode(): raw,g=m(t_query); c=.025*torch.tanh(raw)*torch.sigmoid(g); pred=torch.exp(torch.clamp(parent_query+c,-2,8)).cpu().numpy()
 d=Path(job);d.mkdir(parents=True,exist_ok=True);torch.save({'model':m.state_dict(),'optimizer':o.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'spec':spec,'steps':steps,'source_sha256':SOURCE_SHA,'data_sha256':DATA_SHA},d/'checkpoint.pt');return {'pred':pred,'spec':spec,'job':str(d)}
def head_predict(spec,ttrain,ytrain,ptr,tq,pq,seed,job):
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); tt=torch.as_tensor(ttrain,dtype=torch.float32,device=dev); yy=torch.as_tensor(np.log(np.maximum(ytrain,1e-5)),dtype=torch.float32,device=dev); pp=torch.as_tensor(np.log(np.maximum(ptr,1e-5)),dtype=torch.float32,device=dev); qq=torch.as_tensor(tq,dtype=torch.float32,device=dev); qp=torch.as_tensor(np.log(np.maximum(pq,1e-5)),dtype=torch.float32,device=dev);m=Head(tt.shape[1],spec).to(dev);o=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.001)
 for _ in range(HEAD_STEPS):
  o.zero_grad(set_to_none=True);raw,g=m(tt);c=.025*torch.tanh(raw)*torch.sigmoid(g);loss=torch.nn.functional.smooth_l1_loss(c,yy-pp)+.02*c.square().mean()+.0005*torch.sigmoid(g).mean();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),3);o.step()
 with torch.inference_mode():raw,g=m(qq);return torch.exp(torch.clamp(qp+.025*torch.tanh(raw)*torch.sigmoid(g),-2,8)).cpu().numpy()
def split3(n,seed):a=np.arange(n);np.random.default_rng(seed).shuffle(a);return np.array_split(a,3)
def run_dev(dev,X,Y,cap,run):
 a,b,pa,pb=cap['a'],cap['b'],cap['pa'],cap['pb'];parts=split3(len(a),SEED+dev);oof=np.zeros((len(a),13),np.float32); token_jobs=[]
 for k,hold in enumerate(parts):
  tr=np.concatenate([p for j,p in enumerate(parts) if j!=k]);oof[hold]=expert_tokens(X[a[tr]],Y[a[tr]],X[a[hold]],SEED+dev*100+k,run/f'dev{dev}'/f'oof_{k:02d}')
 torch.save({'oof_tokens':oof,'fit_idx':a,'parent':pa,'source_sha256':SOURCE_SHA},run/f'dev{dev}'/'OOF_TOKENS.pt')
 logits=torch.zeros(len(ARCHES),requires_grad=True);pol=torch.optim.Adam([logits],lr=.12);tried=set();fails=0;best=None;timeline=[];ctx=get_context('spawn')
 with ProcessPoolExecutor(max_workers=WORKERS,mp_context=ctx) as pool:
  for seg in range(MAX_SEG):
   av=[i for i in range(len(ARCHES)) if i not in tried];g=torch.Generator().manual_seed(SEED+dev*1000+seg);chosen=[av[i] for i in torch.multinomial(torch.softmax(logits.detach()[av],0),GROUP,replacement=False,generator=g).tolist()];tried.update(chosen);hold=parts[seg%3];tr=np.concatenate([p for j,p in enumerate(parts) if j!=seg%3]);tasks=[(ARCHES[i],oof[tr],Y[a[tr]],pa[tr],oof[hold],pa[hold],SEED+dev*10000+seg*100+j,HEAD_STEPS,run/f'dev{dev}'/f'segment_{seg:02d}'/f'arch_{i:02d}') for j,i in enumerate(chosen)];outs=list(pool.map(head_trial,tasks));rows=[];rews=[]
   for i,z in zip(chosen,outs):
    gain=wmape(pa[hold],Y[a[hold]])-wmape(z['pred'],Y[a[hold]]);r=float(np.min(gain)+.25*np.mean(gain));row={'arch_id':i,'spec':ARCHES[i],'inner_gain':gain.tolist(),'reward':r,'job':z['job']};rows.append(row);rews.append(r);best=row if best is None or r>best['reward'] else best
   rr=torch.tensor(rews);adv=(rr-rr.mean())/(rr.std(unbiased=False)+1e-7);lp=torch.log_softmax(logits,0)[torch.tensor(chosen)];loss=-(lp*adv.detach()).mean()-.003*torch.distributions.Categorical(logits=logits).entropy();pol.zero_grad();loss.backward();pol.step();dual=any(np.all(np.asarray(r['inner_gain'])>1e-6) for r in rows);fails=0 if dual else fails+1;decision='deepen' if dual else ('branch' if fails<4 else 'stop');rec={'segment':seg,'chosen':chosen,'trials':rows,'decision':decision,'failed_segments':fails};timeline.append(rec);(run/f'dev{dev}'/f'segment_{seg:02d}.json').write_text(json.dumps(rec,indent=2));
   if decision=='stop':break
 # Full outer experts fit only on outer-train; head fit on OOF tokens and scores outer-valid.
 full=expert_tokens(X[cap['ti']],Y[cap['ti']],X[cap['vi']],SEED+70000+dev,run/f'dev{dev}'/'outer_experts'); pred=head_predict(best['spec'],oof,Y[a],pa,np.asarray(full),cap['pv'],SEED+80000+dev,run/f'dev{dev}'/'outer_head');base=wmape(cap['pv'],Y[cap['vi']]);out=wmape(pred,Y[cap['vi']]);gain=base-out;return {'dev':dev,'selected':best,'outer_parent_wmape':base.tolist(),'outer_candidate_wmape':out.tolist(),'outer_gain':gain.tolist(),'both_positive':bool(np.all(gain>1e-6)),'failed_segments':fails,'segments':len(timeline),'source_sha256':SOURCE_SHA}
def main():
 OUT.mkdir(parents=True,exist_ok=True);run=OUT/(time.strftime('run_%Y%m%d_%H%M%S'));run.mkdir(parents=True);z=np.load(DATA,allow_pickle=False);X=z['X'].astype(np.float32);Y=z['y'].astype(np.float32);freeze={'schema':'expert_token_dream_freeze_v5','source_sha256':SOURCE_SHA,'data_sha256':DATA_SHA,'workers':WORKERS,'cuda_workers':WORKERS,'expert_count':13,'nested_oof_tokens':True,'outer_valid_labels_in_worker':False,'official_feedback_used':False,'test_labels_used':False,'external_pretrained_used':False,'candidate_zip_created':False};(run/'FREEZE.json').write_text(json.dumps(freeze,indent=2));caps={};
 for d in range(3):q=np.load(CAPS/f'dev{d}.npz',allow_pickle=False);caps[d]={k:q[k] for k in q.files}
 res=[run_dev(d,X,Y,caps[d],run) for d in range(3)];passed=all(r['both_positive'] for r in res);out={'schema':'expert_token_dream_result_v5','status':'COMPLETED_DUAL_GATE' if passed else 'COMPLETED_RESEARCH_ONLY_NO_GATE','results':res,'all_three_dual_positive':passed,'candidate_zip_created':False,'official_score':None,'source_sha256':SOURCE_SHA,'data_sha256':DATA_SHA};(run/'RESULT.json').write_text(json.dumps(out,indent=2));print(json.dumps({'status':out['status'],'run':str(run),'outer_gain':[r['outer_gain'] for r in res]},indent=2),flush=True)
if __name__=='__main__':main()
