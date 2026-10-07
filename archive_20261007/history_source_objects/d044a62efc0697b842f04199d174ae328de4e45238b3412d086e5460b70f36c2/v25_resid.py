"""Blind residual population on legal nested parent packets."""
from __future__ import annotations
import argparse, hashlib, json, math, random
from pathlib import Path
import numpy as np, torch
from torch import nn
SOURCE=Path(__file__).resolve()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def feat(X,s,mean,std):
 z=(X-mean)/std; base=z.astype(np.float32)
 pairs=((0,1),(2,3),(5,6),(7,8),(9,10),(12,14),(15,16),(17,18),(19,20),(3,4),(8,11),(10,13))
 pp=np.stack([z[:,i]*z[:,j] for i,j in pairs],1).astype(np.float32)
 nl=np.concatenate([np.tanh(z[:,:6]),np.sign(z[:,6:12])*np.sqrt(np.abs(z[:,6:12])+1e-5)],1).astype(np.float32)
 f=np.zeros((len(X),48),np.float32); f[:,:22]=base; f[:,22:22+s['pair_k']]=pp[:,:s['pair_k']]
 if s['nonlinear']: f[:,34:46]=nl
 f[:,:22]*=np.asarray(s['mask'],np.float32)[None,:]; f[:,22:34]*=s['pair_scale']; f[:,34:46]*=s['nl_scale']; return f
class Net(nn.Module):
 def __init__(self,P,H):
  super().__init__(); self.w1=nn.Parameter(torch.randn(P,48,H)*math.sqrt(2/48)); self.b1=nn.Parameter(torch.zeros(P,H)); self.w2=nn.Parameter(torch.randn(P,H,H)*math.sqrt(2/H)); self.b2=nn.Parameter(torch.zeros(P,H)); self.w3=nn.Parameter(torch.randn(P,H,2)*math.sqrt(2/H)); self.b3=nn.Parameter(torch.zeros(P,2))
 def forward(self,x):
  h=torch.nn.functional.silu(torch.einsum('pnd,pdh->pnh',x,self.w1)+self.b1[:,None]); h=torch.nn.functional.silu(torch.einsum('pnh,phk->pnk',h,self.w2)+self.b2[:,None]); return torch.einsum('pnh,pho->pno',h,self.w3)+self.b3[:,None]
def mutate(base,rng,n=32):
 out=[]; seen=set()
 while len(out)<n:
  s=json.loads(json.dumps(base)); key=rng.choice(['mask','pair_k','nonlinear','pair_scale','nl_scale','hidden','lr'])
  if key=='mask': s['mask'][int(rng.integers(22))]=float(rng.integers(2))
  elif key=='pair_k': s[key]=int(rng.integers(0,13))
  elif key=='nonlinear': s[key]=bool(rng.integers(2))
  elif key=='pair_scale': s[key]=float(rng.choice([.25,.5,1.,2.]))
  elif key=='nl_scale': s[key]=float(rng.choice([.25,.5,1.]))
  elif key=='hidden': s[key]=int(rng.choice([256,384,512]))
  else: s[key]=float(rng.choice([2e-4,4e-4,8e-4]))
  if sum(s['mask'])<8:s['mask'][int(rng.integers(22))]=1.
  k=json.dumps(s,sort_keys=True)
  if k not in seen:seen.add(k);out.append(s)
 return out
def run(packet,base,out,seed,device):
 z=np.load(packet,allow_pickle=False); X=z['X_fit'].astype(np.float32); y=z['y_fit'].astype(np.float32); p=z['parent_fit_oof'].astype(np.float32); Xq=z['X_query'].astype(np.float32); pq=z['parent_query'].astype(np.float32)
 rng=np.random.default_rng(seed); specs=mutate(base,rng,32); P=len(specs); H=max(s['hidden'] for s in specs); mean=X.mean(0); std=np.where(X.std(0)>1e-8,X.std(0),1.).astype(np.float32)
 xa=torch.tensor(np.stack([feat(X,s,mean,std) for s in specs]),device=device); xq=torch.tensor(np.stack([feat(Xq,s,mean,std) for s in specs]),device=device); lp=torch.tensor(np.log(np.clip(p,1e-6,None)),device=device); lq=torch.tensor(np.log(np.clip(pq,1e-6,None)),device=device); yy=torch.tensor(np.log(np.clip(y,1e-6,None)),device=device)
 net=Net(P,H).to(device); opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=5e-4); curves=[]
 for ep in range(180):
  delta=net(xa); pred=lp[None,:,:]+.08*torch.tanh(delta); loss=torch.sqrt((pred-yy[None,:,:])**2+1e-4).mean(); opt.zero_grad(set_to_none=True); loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
  if ep in (0,59,119,179):curves.append({'epoch':ep+1,'loss':float(loss.detach().cpu())})
 with torch.no_grad(): predq=torch.exp(torch.clamp(lq[None,:,:]+.08*torch.tanh(net(xq)),-3,8)).cpu().numpy()
 out.mkdir(parents=True,exist_ok=True); np.save(out/'BLIND_OUTER_PRED.npy',predq); (out/'SPECS.json').write_text(json.dumps(specs,ensure_ascii=False,indent=2)); (out/'CURVES.json').write_text(json.dumps(curves,indent=2)); torch.save({'model':net.state_dict(),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'specs':specs,'packet_sha256':sha(packet)},out/'CHECKPOINT.pt')
 (out/'MANIFEST.json').write_text(json.dumps({'schema':'blind_residual_v25_shrink08','status':'COMPLETED_BLIND_PREDICTION','packet_sha256':sha(packet),'source_sha256':sha(SOURCE),'fit_rows':len(X),'query_rows':len(Xq),'outer_labels_loaded':False,'pred_shape':list(predq.shape),'device':str(device),'population':P,'hidden':H,'epochs':180,'delta_scale':0.08},indent=2),encoding='utf8')
 return {'out':str(out),'shape':list(predq.shape),'device':str(device),'source_sha256':sha(SOURCE),'packet_sha256':sha(packet)}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--packet',type=Path,required=True);ap.add_argument('--base',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=251005);ap.add_argument('--device',default='cuda');a=ap.parse_args(); base=json.loads(a.base.read_text(encoding='utf8')); d=torch.device(a.device if torch.cuda.is_available() else 'cpu'); print(json.dumps(run(a.packet,base,a.out,a.seed,d),indent=2),flush=True)
if __name__=='__main__':main()

