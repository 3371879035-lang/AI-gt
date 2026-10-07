import argparse,hashlib,json,os,sys,time,random
from pathlib import Path
import numpy as np, torch
HERE=Path(__file__).resolve().parent; SRC=HERE/'phase'; sys.path.insert(0,str(SRC/'runtime'))
from mixed_operator import PAIRS,OPS,signed_log1p

def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def jwrite(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def metric(y,p):
 w=(p-y).abs().sum(0)/y.abs().sum(0); return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'local_score':float(100-50*w.sum())}
def seed_all(seed=742):
 random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); torch.use_deterministic_algorithms(True)
class BothResidual(torch.nn.Module):
 def __init__(self,raw,g):
  super().__init__(); r=torch.as_tensor(raw,dtype=torch.float32); self.register_buffer('mean',r[:,:21].mean(0)); self.register_buffer('scale',r[:,:21].std(0,unbiased=False).clamp_min(1e-8)); es=g['edges']; self.register_buffer('pairs',torch.tensor([PAIRS[int(e['pair_id'])] for e in es],dtype=torch.long)); self.register_buffer('ops',torch.tensor([OPS.index(str(e['operator'])) for e in es],dtype=torch.long)); self.register_buffer('targets',torch.tensor([int(e['target']) for e in es],dtype=torch.long)); self.coeff=torch.nn.Parameter(torch.zeros(len(es),3))
 def forward(self,x):
  z=(x[:,:21]-self.mean)/self.scale; u=z[:,self.pairs[:,0]]; v=z[:,self.pairs[:,1]]; prod=u*v; ld=signed_log1p(u)-signed_log1p(v); t=torch.tanh(u+v); spl=torch.stack((t,t.square(),t*t.square()),-1); scalar=torch.where(self.ops[None,:]==0,prod,ld)*self.coeff[None,:,0]; sv=(spl*self.coeff[None,:,:]).sum(-1); ev=torch.where(self.ops[None,:]==2,sv,scalar); return torch.stack([ev[:,self.targets==k].sum(-1) for k in (0,1)],1)
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--root',required=True); ap.add_argument('--genotypes',required=True); ap.add_argument('--output',required=True); ap.add_argument('--steps',type=int,default=2000); a=ap.parse_args(); root=Path(a.root).resolve(); out=Path(a.output).resolve(); out.mkdir(parents=True,exist_ok=True); geno=json.loads((Path(a.genotypes)/'learned_L500.json').read_text()); seed_all(); jwrite(out/'DRIVER.json',{'pid':os.getpid(),'created':time.time(),'exe':sys.executable,'cmdline':sys.argv,'steps':a.steps,'query_truth_present':False}); points=[500,1000,1500,2000]; rows=[]
 for fi in range(3):
  z=np.load(root/f'fold{fi}'/'train_packet.npz'); h=np.load(root/f'fold{fi}'/'held_features.npz'); hy=np.load(root/f'fold{fi}'/'held_labels.npz')['y']; raw=torch.tensor(z['raw22'],dtype=torch.float32,device='cuda'); y=torch.tensor(z['y'],dtype=torch.float32,device='cuda'); par=torch.tensor(z['parent_pred'],dtype=torch.float32,device='cuda'); hr=torch.tensor(h['raw22'],dtype=torch.float32,device='cuda'); hp=torch.tensor(h['parent_pred'],dtype=torch.float32,device='cuda'); held_y=torch.tensor(hy,dtype=torch.float32,device='cuda'); seed_all(); m=BothResidual(raw,geno).cuda(); opt=torch.optim.Adam(m.parameters(),lr=.001,betas=(.9,.999),weight_decay=0); gen=torch.Generator(device='cpu').manual_seed(742); foldout=out/f'fold{fi}'; foldout.mkdir(parents=True,exist_ok=True); foldrows=[]
  for step in range(1,a.steps+1):
   ix=torch.randint(len(raw),(128,),generator=gen); d=m(raw[ix]); pred=par[ix]*torch.exp(torch.clamp(d,-2.,2.)); loss=((pred-y[ix]).abs()/y.mean(0)).mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
   if step in points:
    m.eval();
    with torch.inference_mode(): dt=m(raw); dh=m(hr); ptr=par*torch.exp(torch.clamp(dt,-2.,2.)); ph=hp*torch.exp(torch.clamp(dh,-2.,2.))
    snap={'schema':'operator_deep_v6_state_v1','step':step,'model':m.state_dict(),'optimizer':opt.state_dict(),'generator':gen.get_state(),'python':random.getstate(),'numpy':np.random.get_state(),'cuda':torch.cuda.get_rng_state_all()}; torch.save(snap,foldout/f'step{step:04d}.pt'); rec={'fold':fi,'step':step,'parent_held':metric(held_y,hp),'residual_held':metric(held_y,ph),'parent_train':metric(y,par),'residual_train':metric(y,ptr),'delta_held_abs_mean':float(dh.abs().mean()),'delta_train_abs_mean':float(dt.abs().mean()),'checkpoint_sha256':sha(foldout/f'step{step:04d}.pt')}; foldrows.append(rec); m.train()
  jwrite(foldout/'RESULTS.json',{'fold':fi,'rows':foldrows}); rows.extend(foldrows)
 jwrite(out/'COMPLETED.json',{'schema':'operator_deep_v6','status':'COMPLETED','steps':a.steps,'checkpoints':points,'rows':rows,'query_truth_present':False,'genotype_sha256':sha(Path(a.genotypes)/'learned_L500.json')})
if __name__=='__main__': main()
