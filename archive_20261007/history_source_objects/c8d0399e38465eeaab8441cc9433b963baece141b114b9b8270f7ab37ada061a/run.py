import argparse,json,hashlib,os,random,time
from pathlib import Path
import numpy as np,torch
from torch import nn

def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def seed(s=742):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s);torch.use_deterministic_algorithms(True)
def metric(y,p):
 w=(p-y).abs().sum(0)/y.abs().sum(0);return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'local_score':float(100-50*w.sum())}
class R(nn.Module):
 def __init__(self,raw):
  super().__init__();r=torch.tensor(raw,dtype=torch.float32);self.register_buffer('m',r[:,:21].mean(0));self.register_buffer('s',r[:,:21].std(0,unbiased=False).clamp_min(1e-8));self.w=nn.Linear(22,2);nn.init.zeros_(self.w.weight);nn.init.zeros_(self.w.bias)
 def forward(self,x):
  x=torch.as_tensor(x,dtype=self.m.dtype,device=self.m.device);return self.w(torch.cat([(x[:,:21]-self.m)/self.s,x[:,21:22]],1))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--out',required=True);ap.add_argument('--steps',type=int,default=2000);a=ap.parse_args();root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);seed();json.dump({'schema':'robust_parent_residual_v1','seed':742,'steps':a.steps,'lr':.001,'loss':'Huber_beta_1_fixed','zero_output_init':True,'query_truth_present':False},(out/'FREEZE.json').open('w'),indent=2);rows=[];pts=[500,1000,1500,2000]
 for fi in range(3):
  z=np.load(root/f'fold{fi}'/'train_packet.npz');h=np.load(root/f'fold{fi}'/'held_features.npz');hy=np.load(root/f'fold{fi}'/'held_labels.npz')['y'];raw=torch.tensor(z['raw22'],dtype=torch.float32,device='cuda');y=torch.tensor(z['y'],dtype=torch.float32,device='cuda');par=torch.tensor(z['parent_pred'],dtype=torch.float32,device='cuda');hr=torch.tensor(h['raw22'],dtype=torch.float32,device='cuda');hp=torch.tensor(h['parent_pred'],dtype=torch.float32,device='cuda');held=torch.tensor(hy,dtype=torch.float32,device='cuda');seed();m=R(raw).cuda();o=torch.optim.Adam(m.parameters(),lr=.001);g=torch.Generator().manual_seed(742);fo=out/f'fold{fi}';fo.mkdir(parents=True,exist_ok=True);fr=[]
  for step in range(1,a.steps+1):
   ix=torch.randint(len(raw),(128,),generator=g);d=m(raw[ix]);pred=par[ix]*torch.exp(torch.clamp(d,-.2,.2));loss=torch.nn.functional.smooth_l1_loss((pred-y[ix])/y.mean(0),torch.zeros_like(pred),beta=1.0);o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);o.step()
   if step in pts:
    m.eval();
    with torch.inference_mode():dt=m(raw);dh=m(hr);ptr=par*torch.exp(torch.clamp(dt,-.2,.2));ph=hp*torch.exp(torch.clamp(dh,-.2,.2))
    st={'schema':'robust_residual_state_v1','step':step,'model':m.state_dict(),'optimizer':o.state_dict(),'generator':g.get_state(),'python':random.getstate(),'numpy':np.random.get_state(),'cuda':torch.cuda.get_rng_state_all()};torch.save(st,fo/f'step{step:04d}.pt');rec={'fold':fi,'step':step,'parent_held':metric(held,hp),'residual_held':metric(held,ph),'parent_train':metric(y,par),'residual_train':metric(y,ptr),'checkpoint_sha256':sha(fo/f'step{step:04d}.pt')};fr.append(rec);rows.append(rec);m.train()
  (fo/'RESULTS.json').write_text(json.dumps({'fold':fi,'rows':fr},indent=2))
 (out/'COMPLETED.json').write_text(json.dumps({'schema':'robust_parent_residual_v1','status':'COMPLETED','rows':rows,'query_truth_present':False},indent=2))
if __name__=='__main__':main()
