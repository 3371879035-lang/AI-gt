"""Transformer/MoE blind outer run on legal nested parent packets."""
from __future__ import annotations
import argparse,hashlib,json,math,random,time
from pathlib import Path
import numpy as np, torch
from torch import nn
SOURCE=Path(__file__).resolve()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
class AttnMoE(nn.Module):
 def __init__(self,d=64,heads=4,experts=4,layers=2):
  super().__init__(); self.tok=nn.Linear(1,d); self.parent=nn.Linear(2,d); self.pos=nn.Parameter(torch.zeros(1,24,d)); layer=nn.TransformerEncoderLayer(d_model=d,nhead=heads,dim_feedforward=4*d,dropout=.05,activation='gelu',batch_first=True,norm_first=True); self.enc=nn.TransformerEncoder(layer,num_layers=layers); self.norm=nn.LayerNorm(d); self.gate=nn.Linear(d,experts); self.experts=nn.ModuleList([nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,2)) for _ in range(experts)])
 def forward(self,x,p):
  h=self.tok(x.unsqueeze(-1)); pt=self.parent(p).unsqueeze(1); h=self.enc(torch.cat([h,pt],1)+self.pos[:,:x.shape[1]+1]); q=self.norm(h.mean(1)); w=torch.softmax(self.gate(q),-1); vals=torch.stack([e(q) for e in self.experts],1); return (w.unsqueeze(-1)*vals).sum(1)
def specs_for(base):
 masks=[base['mask'],[1.]*22,[1 if i in (0,3,5,7,8,9,10,12,14,15,16,17,18,19,20,21) else 0 for i in range(22)],[1 if i%2==0 else 0 for i in range(22)]]
 return [{'name':'raw_h4','mask':masks[0],'d':64,'heads':4,'experts':4,'layers':2,'scale':.08},{'name':'dense_h8','mask':masks[1],'d':96,'heads':8,'experts':8,'layers':2,'scale':.06},{'name':'process_h4','mask':masks[2],'d':64,'heads':4,'experts':8,'layers':3,'scale':.05},{'name':'even_h8','mask':masks[3],'d':96,'heads':8,'experts':4,'layers':2,'scale':.06}]
def run(packet,base_path,out,seed,device):
 z=np.load(packet,allow_pickle=False); X=z['X_fit'].astype(np.float32); y=z['y_fit'].astype(np.float32); p=z['parent_fit_oof'].astype(np.float32); Xq=z['X_query'].astype(np.float32); pq=z['parent_query'].astype(np.float32); base=json.loads(Path(base_path).read_text())
 specs=specs_for(base); mean=X.mean(0); std=np.where(X.std(0)>1e-8,X.std(0),1.).astype(np.float32); Xs=(X-mean)/std; Xqs=(Xq-mean)/std; yp=np.log(np.clip(y,1e-6,None)); lp=np.log(np.clip(p,1e-6,None)); lq=np.log(np.clip(pq,1e-6,None)); preds=[]; curves=[]; out.mkdir(parents=True,exist_ok=True); torch.set_float32_matmul_precision('high')
 for vi,s in enumerate(specs):
  random.seed(seed+vi); np.random.seed(seed+vi); torch.manual_seed(seed+vi); torch.cuda.manual_seed_all(seed+vi); dv=torch.device(device); mask=np.asarray(s['mask'],np.float32); xt=torch.tensor(Xs*mask,device=dv); xqt=torch.tensor(Xqs*mask,device=dv); pt=torch.tensor(lp,device=dv); yt=torch.tensor(yp,device=dv); qpt=torch.tensor(lq,device=dv); model=AttnMoE(s['d'],s['heads'],s['experts'],s['layers']).to(dv); opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=4e-4); cv=[]
  for ep in range(120):
   delta=model(xt,pt); pred=pt+float(s['scale'])*torch.tanh(delta); loss=torch.sqrt((pred-yt)**2+1e-4).mean()+.01*torch.abs(delta).mean(); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2.); opt.step()
   if ep in (0,59,119):cv.append({'epoch':ep+1,'fit_loss':float(loss.detach().cpu())})
  with torch.no_grad(): predq=torch.exp(torch.clamp(qpt+float(s['scale'])*torch.tanh(model(xqt,qpt)),-3,8)).cpu().numpy()
  preds.append(predq); curves.append({'spec':s,'curves':cv}); torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'spec':s,'packet_sha256':sha(packet)},out/f'CHECKPOINT_{vi}.pt')
 pred=np.stack(preds,0); np.save(out/'BLIND_OUTER_PRED.npy',pred); (out/'SPECS.json').write_text(json.dumps(specs,ensure_ascii=False,indent=2)); (out/'CURVES.json').write_text(json.dumps(curves,ensure_ascii=False,indent=2)); (out/'MANIFEST.json').write_text(json.dumps({'schema':'transformer_moe_blind_v26','status':'COMPLETED_BLIND_PREDICTION','packet_sha256':sha(packet),'source_sha256':sha(SOURCE),'fit_rows':len(X),'query_rows':len(Xq),'outer_labels_loaded':False,'pred_shape':list(pred.shape),'device':str(device),'dream_policy':'fixed replay-derived four-way architecture set; no outer feedback'},ensure_ascii=False,indent=2))
 return {'shape':list(pred.shape),'device':str(device),'packet_sha256':sha(packet),'source_sha256':sha(SOURCE)}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--packet',type=Path,required=True);ap.add_argument('--base',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=251005);a=ap.parse_args(); print(json.dumps(run(a.packet,a.base,a.out,a.seed,torch.device('cuda' if torch.cuda.is_available() else 'cpu')),indent=2),flush=True)
if __name__=='__main__':main()
