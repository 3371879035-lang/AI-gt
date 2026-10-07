"""Combined Dream-RSI/RRSI-style replay + GRPO-style group search + predictive coding.
Research-only worker: outer labels are never loaded. Architecture is selected on an
inner split of outer-train raw rows; then a frozen Transformer residual is fit on
legal nested-parent features and emits blind outer predictions.
"""
from __future__ import annotations
import argparse,hashlib,json,math,random
from pathlib import Path
import numpy as np, torch
from torch import nn
SRC=Path(__file__).resolve()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def wm(p,y): return np.abs(p-y).sum(0)/np.maximum(np.abs(y).sum(0),1e-12)
class Block(nn.Module):
 def __init__(self,d,heads,experts):
  super().__init__();self.t=nn.Linear(1,d);self.pt=nn.Linear(2,d);self.pos=nn.Parameter(torch.zeros(1,24,d));lay=nn.TransformerEncoderLayer(d_model=d,nhead=heads,dim_feedforward=4*d,dropout=.05,activation='gelu',batch_first=True,norm_first=True);self.enc=nn.TransformerEncoder(lay,2);self.norm=nn.LayerNorm(d);self.g=nn.Linear(d,experts);self.e=nn.ModuleList([nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,2)) for _ in range(experts)]);self.rec=nn.Linear(d,1)
 def forward(self,x,p,need_rec=False):
  h=self.t(x.unsqueeze(-1)); q=self.pt(p).unsqueeze(1); z=self.enc(torch.cat([h,q],1)+self.pos[:,:x.shape[1]+1]); z=self.norm(z); c=z.mean(1); a=torch.softmax(self.g(c),-1); v=torch.stack([e(c) for e in self.e],1); out=(a.unsqueeze(-1)*v).sum(1); return (out,z[:,:x.shape[1]]) if need_rec else out
class Policy(nn.Module):
 def __init__(self,n): super().__init__();self.logits=nn.Parameter(torch.zeros(n))
 def sample(self,k): return torch.multinomial(torch.softmax(self.logits,0),k,replacement=False)
 def grpo(self,ids,rewards):
  r=torch.tensor(rewards,dtype=torch.float32,device=self.logits.device); adv=(r-r.mean())/(r.std()+1e-6); lp=torch.log_softmax(self.logits,0)[torch.tensor(ids,device=self.logits.device)]; loss=-(adv*lp).mean(); opt=torch.optim.Adam([self.logits],lr=.12);opt.zero_grad();loss.backward();opt.step();return float(loss.detach().cpu())
def specs():
 masks=[[1.]*22,[1 if i%2==0 else 0 for i in range(22)],[1 if i in (0,3,5,7,8,9,10,12,14,15,16,17,18,19,20,21) else 0 for i in range(22)],[1 if i<11 else 0 for i in range(22)],[1 if i in (2,4,6,8,10,12,14,16,18,20) else 0 for i in range(22)],[1 if i not in (1,5,11,17) else 0 for i in range(22)],[1 if i%3 else 0 for i in range(22)],[1 if i%4 else 0 for i in range(22)]]
 return [{'id':i,'mask':m,'d':d,'heads':h,'experts':e,'scale':sc} for i,(m,d,h,e,sc) in enumerate(zip(masks,[64,64,96,96,80,80,64,96],[4,4,8,8,4,8,4,8],[4,8,8,4,8,4,4,8],[.06,.06,.05,.05,.06,.05,.07,.05]))]
def train_direct(X,y,idx,vid,s,device,seed,epochs=40):
 torch.manual_seed(seed); dv=torch.device(device);mean=X[idx].mean(0);std=np.where(X[idx].std(0)>1e-8,X[idx].std(0),1.).astype(np.float32); mask=np.asarray(s['mask'],np.float32);xt=torch.tensor(((X[idx]-mean)/std)*mask,device=dv);xv=torch.tensor(((X[vid]-mean)/std)*mask,device=dv);yt=torch.tensor(np.log(np.clip(y[idx],1e-6,None)),device=dv);yv=y[vid]; dummy=torch.zeros((len(idx),2),device=dv); dummv=torch.zeros((len(vid),2),device=dv);m=Block(s['d'],s['heads'],s['experts']).to(dv);op=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=4e-4)
 for ep in range(epochs):
  o,z=m(xt,dummy,True); rec=m.rec(z).squeeze(-1); loss=torch.sqrt((o-yt)**2+1e-4).mean()+.03*torch.sqrt((rec-xt)**2+1e-4).mean();op.zero_grad(set_to_none=True);loss.backward();op.step()
 with torch.no_grad(): pred=torch.exp(torch.clamp(m(xv,dummv),-3,8)).cpu().numpy()
 return float(wm(pred,yv).mean()),m

def run(packet,out,seed,device):
 z=np.load(packet,allow_pickle=False);X=z['X_fit'].astype(np.float32);y=z['y_fit'].astype(np.float32);p=z['parent_fit_oof'].astype(np.float32);Xq=z['X_query'].astype(np.float32);pq=z['parent_query'].astype(np.float32);dv=torch.device(device);sp=specs();rng=np.random.default_rng(seed);perm=rng.permutation(len(X));cut=int(.8*len(X));tr=perm[:cut];va=perm[cut:];hist=[];pol=Policy(len(sp)).to(dv);replay=[]
 for round_id in range(2):
  if round_id==0: ids=list(range(len(sp)))
  else: ids=pol.sample(4).detach().cpu().tolist()
  rewards=[]
  for i in ids:
   sc,_=train_direct(X,y,tr,va,sp[i],dv,seed+round_id*100+i,epochs=35); r=-sc; rewards.append(r);hist.append({'round':round_id,'spec':sp[i],'inner_wmape':sc,'reward':r})
  replay.append({'round':round_id,'ids':ids,'rewards':rewards}); pol.grpo(ids,rewards)
 best=max(hist,key=lambda h:h['reward'])['spec']; mask=np.asarray(best['mask'],np.float32);mean=X.mean(0);std=np.where(X.std(0)>1e-8,X.std(0),1.).astype(np.float32);xt=torch.tensor(((X-mean)/std)*mask,device=dv);xq=torch.tensor(((Xq-mean)/std)*mask,device=dv);lp=torch.tensor(np.log(np.clip(p,1e-6,None)),device=dv);lq=torch.tensor(np.log(np.clip(pq,1e-6,None)),device=dv);yt=torch.tensor(np.log(np.clip(y,1e-6,None)),device=dv);m=Block(best['d'],best['heads'],best['experts']).to(dv);op=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=5e-4)
 for ep in range(160):
  d=m(xt,lp); pred=lp+.06*torch.tanh(d);loss=torch.sqrt((pred-yt)**2+1e-4).mean()+.01*torch.abs(d).mean();op.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);op.step()
 with torch.no_grad(): q=torch.exp(torch.clamp(lq+.06*torch.tanh(m(xq,lq)),-3,8)).cpu().numpy()
 out.mkdir(parents=True,exist_ok=True);np.save(out/'BLIND_OUTER_PRED.npy',q);torch.save({'model':m.state_dict(),'optimizer':op.state_dict(),'policy':pol.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'best_spec':best,'replay':replay},out/'CHECKPOINT.pt');(out/'REPLAY_HISTORY.json').write_text(json.dumps(hist,ensure_ascii=False,indent=2));(out/'MANIFEST.json').write_text(json.dumps({'schema':'dream_grpo_predictive_code_v27','status':'COMPLETED_BLIND_PREDICTION','source_sha256':sha(SRC),'packet_sha256':sha(packet),'outer_labels_loaded':False,'inner_policy':'two-round replay + group-relative policy update','predictive_coding':'masked token reconstruction auxiliary loss','architecture':'Transformer+gated-MoE dual residual','best_spec':best},ensure_ascii=False,indent=2));print(json.dumps({'shape':list(q.shape),'best_spec':best,'device':str(dv),'source_sha256':sha(SRC)},ensure_ascii=False),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--packet',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=251005);a=ap.parse_args();run(a.packet,a.out,a.seed,'cuda' if torch.cuda.is_available() else 'cpu')
if __name__=='__main__':main()

