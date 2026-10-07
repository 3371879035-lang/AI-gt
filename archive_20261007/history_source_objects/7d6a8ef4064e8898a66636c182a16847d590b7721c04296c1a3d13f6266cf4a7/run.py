"""Parent-anchored shared-trunk residual MLP, one frozen structural branch."""
import argparse, json, hashlib, os, random, time
from pathlib import Path
import numpy as np, torch
from torch import nn

def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def metric(y,p):
 w=(p-y).abs().sum(0)/y.abs().sum(0); return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'local_score':float(100-50*w.sum())}
def seed_all(s=742):
 random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s); torch.use_deterministic_algorithms(True)
class ResidualMLP(nn.Module):
 def __init__(self,raw):
  super().__init__(); r=torch.as_tensor(raw,dtype=torch.float32); self.register_buffer('mean',r[:,:21].mean(0)); self.register_buffer('scale',r[:,:21].std(0,unbiased=False).clamp_min(1e-8)); self.trunk=nn.Sequential(nn.Linear(22,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU()); self.head=nn.Linear(32,2); nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
 def forward(self,x):
  x=torch.as_tensor(x,dtype=self.mean.dtype,device=self.mean.device); z=(x[:,:21]-self.mean)/self.scale; cat=x[:,21:22]; return self.head(self.trunk(torch.cat([z,cat],1)))
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--root',required=True); ap.add_argument('--output',required=True); ap.add_argument('--steps',type=int,default=2000); a=ap.parse_args(); root=Path(a.root); out=Path(a.output); out.mkdir(parents=True,exist_ok=True); seed_all(); (out/'FREEZE.json').write_text(json.dumps({'schema':'anchored_residual_mlp_v1','seed':742,'steps':a.steps,'lr':.001,'batch':128,'clip':5,'architecture':'22-64-SiLU-32-SiLU-2','zero_output_init':True,'query_truth_present':False},indent=2),encoding='utf-8'); (out/'DRIVER.json').write_text(json.dumps({'pid':os.getpid(),'created':time.time(),'cmdline':__import__('sys').argv}),encoding='utf-8'); points=[500,1000,1500,2000]; rows=[]
 for fi in range(3):
  z=np.load(root/f'fold{fi}'/'train_packet.npz'); h=np.load(root/f'fold{fi}'/'held_features.npz'); hy=np.load(root/f'fold{fi}'/'held_labels.npz')['y']; raw=torch.tensor(z['raw22'],dtype=torch.float32,device='cuda'); y=torch.tensor(z['y'],dtype=torch.float32,device='cuda'); par=torch.tensor(z['parent_pred'],dtype=torch.float32,device='cuda'); hr=torch.tensor(h['raw22'],dtype=torch.float32,device='cuda'); hp=torch.tensor(h['parent_pred'],dtype=torch.float32,device='cuda'); held_y=torch.tensor(hy,dtype=torch.float32,device='cuda'); seed_all(); m=ResidualMLP(raw).cuda(); opt=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=0); gen=torch.Generator(device='cpu').manual_seed(742); fo=out/f'fold{fi}'; fo.mkdir(parents=True,exist_ok=True); fr=[]
  for step in range(1,a.steps+1):
   ix=torch.randint(len(raw),(128,),generator=gen); d=m(raw[ix]); pred=par[ix]*torch.exp(torch.clamp(d,-.4,.4)); loss=((pred-y[ix]).abs()/y.mean(0)).mean(); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),5); opt.step()
   if step in points:
    m.eval();
    with torch.inference_mode(): dt=m(raw); dh=m(hr); ptr=par*torch.exp(torch.clamp(dt,-.4,.4)); ph=hp*torch.exp(torch.clamp(dh,-.4,.4))
    state={'schema':'anchored_residual_mlp_state_v1','step':step,'model':m.state_dict(),'optimizer':opt.state_dict(),'generator':gen.get_state(),'python':random.getstate(),'numpy':np.random.get_state(),'cuda':torch.cuda.get_rng_state_all()}; torch.save(state,fo/f'step{step:04d}.pt'); rec={'fold':fi,'step':step,'parent_held':metric(held_y,hp),'residual_held':metric(held_y,ph),'parent_train':metric(y,par),'residual_train':metric(y,ptr),'delta_held_abs_mean':float(dh.abs().mean()),'checkpoint_sha256':sha(fo/f'step{step:04d}.pt')}; fr.append(rec); rows.append(rec); m.train()
  (fo/'RESULTS.json').write_text(json.dumps({'fold':fi,'rows':fr},indent=2),encoding='utf-8')
 (out/'COMPLETED.json').write_text(json.dumps({'schema':'anchored_residual_mlp_v1','status':'COMPLETED','steps':a.steps,'rows':rows,'query_truth_present':False},indent=2),encoding='utf-8')
if __name__=='__main__': main()
