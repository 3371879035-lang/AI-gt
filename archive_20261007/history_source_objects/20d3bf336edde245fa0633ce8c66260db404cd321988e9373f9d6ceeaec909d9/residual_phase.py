from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, torch

HERE=Path(__file__).resolve().parent; MODEL_SOURCE=HERE/'runtime'
sys.path.insert(0,str(MODEL_SOURCE))
from mixed_operator import PAIRS, OPS, signed_log1p, spline_basis

def sha_bytes(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_obj(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def seed_all(seed=742):
    torch.manual_seed(seed); np.random.seed(seed); torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
class ParentTimeResidual(torch.nn.Module):
    def __init__(self, raw22, genotype):
        super().__init__(); raw=torch.as_tensor(raw22,dtype=torch.float32)
        self.register_buffer('mean',raw[:,:21].mean(0)); self.register_buffer('scale',raw[:,:21].std(0,unbiased=False).clamp_min(1e-8))
        edges=[e for e in genotype['edges'] if int(e['target'])==1]
        self.register_buffer('pairs',torch.tensor([PAIRS[int(e['pair_id'])] for e in edges],dtype=torch.long))
        self.register_buffer('op_ids',torch.tensor([OPS.index(str(e['operator'])) for e in edges],dtype=torch.long))
        self.coeff=torch.nn.Parameter(torch.zeros(len(edges),3))
    def forward(self,raw22):
        z=(raw22[:,:21]-self.mean)/self.scale; u=z[:,self.pairs[:,0]]; v=z[:,self.pairs[:,1]]
        product=u*v; logdiff=signed_log1p(u)-signed_log1p(v); t=torch.tanh(u+v); spl=torch.stack((t,t.square(),t*t.square()),-1)
        scalar=torch.where(self.op_ids[None,:]==0,product,logdiff)*self.coeff[None,:,0]
        spline=(spl*self.coeff[None,:,:]).sum(-1)
        edge=torch.where(self.op_ids[None,:]==2,spline,scalar)
        return edge.sum(-1)
def metric(y,p):
    e=(p-y).abs(); w=e.sum(0)/y.abs().sum(0); return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'local_score':float(100-50*w.sum())}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['train','eval'],required=True); ap.add_argument('--root',required=True); ap.add_argument('--genotypes',required=True); ap.add_argument('--output',required=True); ap.add_argument('--device',default='cuda'); ap.add_argument('--steps',type=int,default=500); a=ap.parse_args()
    seed_all(); root=Path(a.root).resolve(); out=Path(a.output).resolve(); out.mkdir(parents=True,exist_ok=True); dev=torch.device(a.device)
    names=['learned_L500','fixed_product_Lpairs','fixed_spline_residual_Lpairs']; gs={n:json.loads((Path(a.genotypes)/(n+'.json')).read_text(encoding='utf-8')) for n in names}
    gen_hash={n:sha_bytes(Path(a.genotypes)/(n+'.json')) for n in names}; source_hash={'mixed_operator.py':sha_bytes(MODEL_SOURCE/'mixed_operator.py')}
    ident={'pid':os.getpid(),'created':time.time(),'exe':sys.executable,'cmdline':sys.argv,'mode':a.mode,'device':a.device,'query_features_read':False,'query_truth_present':False}
    (out/f'{a.mode.upper()}_DRIVER.json').write_text(json.dumps(ident,indent=2),encoding='utf-8')
    if a.mode=='train':
        for fi in range(3):
            z=np.load(root/f'fold{fi}'/'train_packet.npz'); raw=torch.tensor(z['raw22'],dtype=torch.float32,device=dev); y=torch.tensor(z['y'],dtype=torch.float32,device=dev); parent=torch.tensor(z['parent_pred'],dtype=torch.float32,device=dev)
            for n in names:
                seed_all(742); m=ParentTimeResidual(raw,gs[n]).to(dev); opt=torch.optim.Adam(m.parameters(),lr=.001,betas=(.9,.999),weight_decay=0.)
                gen=torch.Generator(device='cpu').manual_seed(742); losses=[]
                for step in range(a.steps):
                    idx=torch.randint(len(raw),(128,),generator=gen); delta=m(raw[idx]); pred=parent[idx].clone(); pred[:,1]=parent[idx,1]*torch.exp(torch.clamp(delta,-2.,2.)); loss=((pred[:,1]-y[idx,1]).abs()/y[:,1].mean()).mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
                arm=out/f'fold{fi}'/n; arm.mkdir(parents=True,exist_ok=True); torch.save({'state':m.state_dict(),'mean':m.mean.detach().cpu(),'scale':m.scale.detach().cpu(),'genotype':gs[n],'steps':a.steps,'source_sha256':source_hash,'genotype_sha256':gen_hash[n],'train_packet_sha256':sha_bytes(root/f'fold{fi}'/'train_packet.npz')},arm/'checkpoint.pt')
                (arm/'TRAIN_COMPLETED.json').write_text(json.dumps({'fold':fi,'arm':n,'steps':a.steps,'final_loss':losses[-1],'checkpoint_sha256':sha_bytes(arm/'checkpoint.pt'),'query_truth_present':False},indent=2),encoding='utf-8')
            (out/f'fold{fi}'/'TRAINING_CLOSED.json').write_text(json.dumps({'fold':fi,'arms':names,'held_labels_read':False,'closed_at':time.time()},indent=2),encoding='utf-8')
        (out/'TRAIN_COMPLETED.json').write_text(json.dumps({'schema':'parent_anchored_operator_train_v1','status':'COMPLETED','arms':names,'steps':a.steps,'source_sha256':source_hash,'genotype_sha256':gen_hash,'query_truth_present':False},indent=2),encoding='utf-8'); return
    # Eval mode is a separate process and is the first place held labels are opened.
    rows=[]
    for fi in range(3):
        z=np.load(root/f'fold{fi}'/'train_packet.npz'); raw=torch.tensor(z['raw22'],dtype=torch.float32,device=dev); y=torch.tensor(z['y'],dtype=torch.float32,device=dev)
        h=np.load(root/f'fold{fi}'/'held_features.npz'); hr=torch.tensor(h['raw22'],dtype=torch.float32,device=dev); hp=torch.tensor(h['parent_pred'],dtype=torch.float32,device=dev); hy=torch.tensor(np.load(root/f'fold{fi}'/'held_labels.npz')['y'],dtype=torch.float32,device=dev)
        for n in names:
            ck=torch.load(out/f'fold{fi}'/n/'checkpoint.pt',map_location='cpu',weights_only=False); m=ParentTimeResidual(raw,ck['genotype']).to(dev); m.load_state_dict(ck['state']); m.eval();
            with torch.inference_mode():
                dtr=m(raw); ptr=y.new_tensor(z['parent_pred']); ptr[:,1]=ptr[:,1]*torch.exp(torch.clamp(dtr,-2.,2.)); dh=m(hr); ph=hp.clone(); ph[:,1]=ph[:,1]*torch.exp(torch.clamp(dh,-2.,2.))
            rec={'fold':fi,'arm':n,'parent_train_metrics':metric(y,ptr),'parent_held_metrics':metric(hy,hp),'residual_train_metrics':metric(y,ptr),'residual_held_metrics':metric(hy,ph),'delta_train_abs_mean':float(dtr.abs().mean()),'delta_held_abs_mean':float(dh.abs().mean()),'checkpoint_sha256':sha_bytes(out/f'fold{fi}'/n/'checkpoint.pt'),'held_labels_read_after_training':True}
            (out/f'fold{fi}'/n/'RESULT.json').write_text(json.dumps(rec,indent=2,allow_nan=False),encoding='utf-8'); rows.append(rec)
    agg={}
    for n in names:
        rr=[r for r in rows if r['arm']==n]; agg[n]={k:float(np.mean([r['residual_held_metrics'][k] for r in rr])) for k in ('wmape_iron','wmape_time','local_score')}; agg[n]['parent_fold_scores']=[r['parent_held_metrics']['local_score'] for r in rr]; agg[n]['residual_fold_scores']=[r['residual_held_metrics']['local_score'] for r in rr]
    final={'schema':'parent_anchored_operator_eval_v1','status':'COMPLETED','rows':rows,'aggregate':agg,'source_sha256':source_hash,'genotype_sha256':gen_hash,'held_labels_read_after_training':True,'query_truth_present':False}; final['result_sha256']=sha_obj(final); (out/'EVAL_COMPLETED.json').write_text(json.dumps(final,indent=2,allow_nan=False),encoding='utf-8')
if __name__=='__main__': main()
