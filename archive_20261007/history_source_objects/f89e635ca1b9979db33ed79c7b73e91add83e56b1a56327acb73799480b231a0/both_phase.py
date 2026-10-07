from __future__ import annotations
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent; RUNTIME=HERE/'runtime'; sys.path.insert(0,str(RUNTIME))
from mixed_operator import PAIRS,OPS,signed_log1p
def sha_bytes(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_obj(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def seed_all(seed=742): torch.manual_seed(seed); np.random.seed(seed); torch.use_deterministic_algorithms(True); torch.cuda.manual_seed_all(seed)
class BothResidual(torch.nn.Module):
    def __init__(self,raw,g):
        super().__init__(); r=torch.as_tensor(raw,dtype=torch.float32); self.register_buffer('mean',r[:,:21].mean(0)); self.register_buffer('scale',r[:,:21].std(0,unbiased=False).clamp_min(1e-8)); es=g['edges']; self.register_buffer('pairs',torch.tensor([PAIRS[int(e['pair_id'])] for e in es],dtype=torch.long)); self.register_buffer('ops',torch.tensor([OPS.index(str(e['operator'])) for e in es],dtype=torch.long)); self.register_buffer('targets',torch.tensor([int(e['target']) for e in es],dtype=torch.long)); self.coeff=torch.nn.Parameter(torch.zeros(len(es),3))
    def forward(self,x):
        z=(x[:,:21]-self.mean)/self.scale; u=z[:,self.pairs[:,0]]; v=z[:,self.pairs[:,1]]; prod=u*v; ld=signed_log1p(u)-signed_log1p(v); t=torch.tanh(u+v); spl=torch.stack((t,t.square(),t*t.square()),-1); scalar=torch.where(self.ops[None,:]==0,prod,ld)*self.coeff[None,:,0]; sv=(spl*self.coeff[None,:,:]).sum(-1); ev=torch.where(self.ops[None,:]==2,sv,scalar); out=[]
        for k in (0,1): out.append(ev[:,self.targets==k].sum(-1))
        return torch.stack(out,1)
def metric(y,p): w=(p-y).abs().sum(0)/y.abs().sum(0); return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'local_score':float(100-50*w.sum())}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['train','eval'],required=True); ap.add_argument('--root',required=True); ap.add_argument('--genotypes',required=True); ap.add_argument('--output',required=True); ap.add_argument('--device',default='cuda'); ap.add_argument('--steps',type=int,default=500); a=ap.parse_args(); dev=torch.device(a.device); root=Path(a.root).resolve(); out=Path(a.output).resolve(); out.mkdir(parents=True,exist_ok=True); names=['learned_L500']; gs={n:json.loads((Path(a.genotypes)/(n+'.json')).read_text()) for n in names}; seed_all(); ident={'pid':os.getpid(),'created':time.time(),'exe':sys.executable,'cmdline':sys.argv,'mode':a.mode,'query_truth_present':False}; (out/f'{a.mode.upper()}_DRIVER.json').write_text(json.dumps(ident,indent=2),encoding='utf-8')
    if a.mode=='train':
        for fi in range(3):
            z=np.load(root/f'fold{fi}'/'train_packet.npz'); raw=torch.tensor(z['raw22'],dtype=torch.float32,device=dev); y=torch.tensor(z['y'],dtype=torch.float32,device=dev); par=torch.tensor(z['parent_pred'],dtype=torch.float32,device=dev); n='learned_L500'; seed_all(); m=BothResidual(raw,gs[n]).to(dev); opt=torch.optim.Adam(m.parameters(),lr=.001,betas=(.9,.999),weight_decay=0); gen=torch.Generator().manual_seed(742)
            for _ in range(a.steps):
                ix=torch.randint(len(raw),(128,),generator=gen); d=m(raw[ix]); pred=par[ix]*torch.exp(torch.clamp(d,-2.,2.)); loss=((pred-y[ix]).abs()/y.mean(0)).mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            arm=out/f'fold{fi}'/n; arm.mkdir(parents=True,exist_ok=True); torch.save({'state':m.state_dict(),'genotype':gs[n],'steps':a.steps,'checkpoint_sha256_source':sha_bytes(Path(a.genotypes)/(n+'.json'))},arm/'checkpoint.pt')
        (out/'TRAIN_COMPLETED.json').write_text(json.dumps({'schema':'parent_anchored_both_target_train_v1','status':'COMPLETED','query_truth_present':False},indent=2),encoding='utf-8'); return
    rows=[]
    for fi in range(3):
        z=np.load(root/f'fold{fi}'/'train_packet.npz'); h=np.load(root/f'fold{fi}'/'held_features.npz'); hy=np.load(root/f'fold{fi}'/'held_labels.npz')['y']; raw=torch.tensor(z['raw22'],dtype=torch.float32,device=dev); y=torch.tensor(z['y'],dtype=torch.float32,device=dev); par=torch.tensor(z['parent_pred'],dtype=torch.float32,device=dev); hr=torch.tensor(h['raw22'],dtype=torch.float32,device=dev); hp=torch.tensor(h['parent_pred'],dtype=torch.float32,device=dev); held_y=torch.tensor(hy,dtype=torch.float32,device=dev); ck=torch.load(out/f'fold{fi}'/'learned_L500'/'checkpoint.pt',map_location='cpu',weights_only=False); m=BothResidual(raw,ck['genotype']).to(dev); m.load_state_dict(ck['state']); m.eval();
        with torch.inference_mode(): dt=m(raw); dh=m(hr); ptr=par*torch.exp(torch.clamp(dt,-2.,2.)); ph=hp*torch.exp(torch.clamp(dh,-2.,2.))
        rec={'fold':fi,'parent_held':metric(held_y,hp),'residual_held':metric(held_y,ph),'parent_train':metric(y,par),'residual_train':metric(y,ptr),'delta_held_abs_mean':float(dh.abs().mean()),'delta_train_abs_mean':float(dt.abs().mean()),'checkpoint_sha256':sha_bytes(out/f'fold{fi}'/'learned_L500'/'checkpoint.pt')}; rows.append(rec); (out/f'fold{fi}'/'learned_L500'/'RESULT_BOTH.json').write_text(json.dumps(rec,indent=2),encoding='utf-8')
    final={'schema':'parent_anchored_both_target_eval_v1','status':'COMPLETED','rows':rows,'aggregate_parent':{k:float(np.mean([r['parent_held'][k] for r in rows])) for k in ('wmape_iron','wmape_time','local_score')},'aggregate_residual':{k:float(np.mean([r['residual_held'][k] for r in rows])) for k in ('wmape_iron','wmape_time','local_score')},'held_labels_read_after_training':True,'query_truth_present':False}; final['result_sha256']=sha_obj(final); (out/'EVAL_COMPLETED.json').write_text(json.dumps(final,indent=2),encoding='utf-8')
if __name__=='__main__': main()
