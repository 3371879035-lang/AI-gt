import os, json, hashlib, random, copy, time
from pathlib import Path
import numpy as np, torch
ROOT=Path('/home/ubuntu/ai_gt_gpu_20261003/e235_orthogonal_probe_20261004')
POOF=Path('/home/ubuntu/ai_gt_gpu_20261003/cj_om_v1/phase/parents_w07')
OUT=Path('/home/ubuntu/ai_gt_gpu_20261003/noise_weighted_e235_v1'); OUT.mkdir(parents=True,exist_ok=True)
import sys;sys.path.insert(0,str(ROOT))
from warm_sharpness import JointExperts
from sharpness import sharpness_step

def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def seed(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s);torch.use_deterministic_algorithms(True)
def met(y,p):
 w=np.abs(y-p).sum(0)/np.abs(y).sum(0);return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'score':float(100-50*w.sum())}
def load_parent(f): return np.load(POOF/f/f'predictions.npz',allow_pickle=True)
def huber_weights(y, poof):
 r=y[:,1]-poof[:,1]; mad=np.median(np.abs(r-np.median(r))); w=np.minimum(1.,1.345*max(float(mad),1e-9)/(np.abs(r)+1e-6)); w=w/max(float(w.mean()),1e-12); return w,float(mad)
def train_one(fold,method,ds,par,yp):
 fi=int(fold[-1]); idx=par['train_idx'].astype(int); valid=par['valid_idx'].astype(int)
 ytr=ds['y'][idx]; xtr=ds['X'][idx]; yva=ds['y'][valid]; xva=ds['X'][valid]
 ptrain=par['train_oof']; pvalid=par['valid_pred']
 w,mad=huber_weights(ytr,ptrain)
 seed(261002+fi)
 base=JointExperts.load(str(ROOT/f'model_{fold}.pt'))
 base.loss_scale=float(ytr[:,1].mean());
 # Keep the saved E235 coupling and all expert bodies as the parent; only coupling updates.
 for expert in base.network.experts:
  for p in expert.parameters(): p.requires_grad_(False)
 base.network.cuda();base.anchor_network.cuda();
 xtr_t=torch.tensor(xtr,dtype=torch.float32,device='cuda'); ytr_t=torch.tensor(ytr[:,1],dtype=torch.float64,device='cuda'); ptr_t=torch.tensor(ptrain[:,1],dtype=torch.float64,device='cuda');wt_t=torch.tensor(w,dtype=torch.float64,device='cuda');
 xva_t=torch.tensor(xva,dtype=torch.float32,device='cuda');
 inputs=[a.cuda() for a in base.network.inputs(xtr)]; anchor=base.anchor_network.values(inputs)
 opt=torch.optim.AdamW([p for p in base.network.parameters() if p.requires_grad],lr=.0003,weight_decay=0.)
 rng=np.random.default_rng(261002+fi); bs=128; rows=[]
 def predict_numpy(x,parent):
  base.network.eval();
  with torch.inference_mode():
   ins=[a.cuda() for a in base.network.inputs(x)]; anc=base.anchor_network.values(ins); d=base.network.delta(ins,anc,base.loss_scale).detach().cpu().numpy(); out=parent.copy();out[:,1]+=d; return out
 for step in (0,1):
  if step==1:
   order=rng.permutation(len(xtr))
   for start in range(0,len(xtr),bs):
    ids=order[start:start+bs]; ids_t=torch.tensor(ids,dtype=torch.long,device='cuda')
    def closure():
     pred=ptr_t[ids_t]+base.network.delta([a[ids_t] for a in inputs], anchor[ids_t], base.loss_scale)
     err=(pred-ytr_t[ids_t]).abs()/base.loss_scale
     return (err*wt_t[ids_t]).mean() if method=='weighted_huber' else err.mean()
    sharpness_step([p for p in base.network.parameters() if p.requires_grad],opt,closure,.05)
  pt=predict_numpy(xtr,ptrain.copy());pv=predict_numpy(xva,pvalid.copy());
  st={'schema':'noise_weighted_e235_state_v1','fold':fold,'method':method,'step':step,'model':{k:v.detach().cpu() for k,v in base.network.state_dict().items()},'optimizer':opt.state_dict(),'numpy_rng':rng.bit_generator.state,'python_rng':random.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
  torch.save(st,OUT/f'{method}_{fold}_step{step:04d}.pt')
  rows.append({'fold':fold,'method':method,'step':step,'parent_valid':met(yva,pvalid),'new_valid':met(yva,pv),'delta_score':met(yva,pv)['score']-met(yva,pvalid)['score'],'train_parent':met(ytr,ptrain),'train_new':met(ytr,pt),'mad':mad,'weight_min':float(w.min()),'weight_max':float(w.max()),'checkpoint_sha256':sha(OUT/f'{method}_{fold}_step{step:04d}.pt')})
 return rows

def main():
 z=np.load(ROOT/'dataset.npz',allow_pickle=True); rows=[]; ds={k:z[k] for k in z.files}
 for fold in ('dev0','dev1','dev2'):
  par=load_parent(fold)
  for method in ('weighted_huber','unweighted_control'): rows += train_one(fold,method,ds,par,ds['y'])
 result={'schema':'noise_weighted_e235_result_v1','status':'COMPLETED','rows':rows,'source_hashes':{n:sha(ROOT/n) for n in ('warm_sharpness.py','sharpness.py','dataset.npz')},'parent_oof_hashes':{f:sha(POOF/f/'predictions.npz') for f in ('dev0','dev1','dev2')},'query_truth_present':False,'original689_read':False}
 (OUT/'RESULT.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
