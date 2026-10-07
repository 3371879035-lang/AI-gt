from __future__ import annotations
import os, json, hashlib, random, importlib.util, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch
ROOT=Path(r'D:\AI+钢铁4\research\overnight_cpu_20261005\grpo_architecture_v1'); DATA=Path(r'D:\AI+钢铁4\research\dual_oof5_v1\remote_package\dataset.npz'); PARENT=Path(r'D:\AI+钢铁4\research\dual_oof5_v1\remote_package\parents_w07'); SEED=742
spec=importlib.util.spec_from_file_location('pred',ROOT/'predictor.py'); pred=importlib.util.module_from_spec(spec); sys.modules['pred']=pred; spec.loader.exec_module(pred)

def wmape(p,y): return np.abs(p-y).sum(0)/np.abs(y).sum(0)
def graph_from(g):
    shared=None if g.get('shared') is None else int(g['shared']['pair_id'])
    iron=tuple(int(e['pair_id']) for e in g.get('iron',[])); tim=tuple(int(e['pair_id']) for e in g.get('time',[]))
    return pred.GraphSpec(g['mode'],shared,iron,tim)
def worker(args):
 gdict,Xa,ya,Xb,yb,seed=args; g=graph_from(gdict); torch.set_num_threads(int(os.environ.get('GRPO_TORCH_THREADS','2'))); torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
 m=pred.fit_from_scratch(torch.tensor(Xa),torch.tensor(ya),g,updates=300,batch_size=128,seed=742)
 with torch.inference_mode(): q=m(torch.tensor(Xb)).numpy()
 return {'graph':gdict,'wmape':wmape(q,yb).tolist(),'pred':q}

def graph_logp(gen,g):
 ls=[gen.mode_logits,gen.shared_pair_logits,gen.iron_pair_logits,gen.time_pair_logits]; val=ls[0].log_softmax(-1)[0 if g.mode=='shared' else 1]; forb=set()
 if g.mode=='shared': val=val+ls[1].log_softmax(-1)[g.shared_pair]; forb.add(g.shared_pair)
 mask=ls[2].clone(); mask[list(forb)]=-torch.inf; val=val+mask.log_softmax(-1)[g.iron_pairs[0]]; forb.add(g.iron_pairs[0]); mask=ls[3].clone(); mask[list(forb)]=-torch.inf; val=val+mask.log_softmax(-1)[g.time_pairs[0]]; return val

def main():
 z=np.load(DATA,allow_pickle=True); X=z['X'].astype(np.float32); y=z['y'].astype(np.float32); X[:,-1]-=1
 p=np.load(PARENT/'dev0'/'predictions.npz',allow_pickle=True); tr=p['selection_train_idx'].astype(int); va=p['selection_valid_idx'].astype(int); Xa,ya,Xb,yb=X[tr],y[tr],X[va],y[va]; base=wmape(p['selection_valid_pred'],yb)
 gen=pred.CategoricalGraphGenerator(); ref=[v.detach().clone() for v in gen.parameters()]; opt=torch.optim.Adam(gen.parameters(),lr=0.05); records=[]
 with ProcessPoolExecutor(max_workers=8) as pool:
  for it in range(5):
   samples=[]; old=[]
   for j in range(4):
    g,lp=gen.sample(generator=torch.Generator().manual_seed(SEED+it*10+j)); samples.append(g); old.append(lp.detach())
   args=[(g.as_dict(),Xa,ya,Xb,yb,SEED) for g in samples]
   outs=list(pool.map(worker,args)); rewards=[]
   for o in outs:
    gain=base-np.asarray(o['wmape']); o['gain_vs_parent']=gain.tolist(); o['reward']=float(min(gain)+.25*gain.mean()); rewards.append(o['reward']); o.pop('pred',None)
   rr=torch.tensor(rewards); adv=(rr-rr.mean())/(rr.std(unbiased=False)+1e-8); oldlp=torch.stack(old); newlp=torch.stack([graph_logp(gen,g) for g in samples]); ratio=torch.exp(newlp-oldlp); clip=ratio.clamp(.8,1.2); ref_logits=[v.detach() for v in gen.parameters()]; kl=0.0
   for v,r in zip(gen.parameters(),ref): kl=kl+torch.sum(torch.softmax(v,0)*(torch.log_softmax(v,0)-torch.log_softmax(r,0)))
   loss=-(torch.minimum(ratio*adv.detach(),clip*adv.detach())).mean()+.02*kl-.005*sum(torch.distributions.Categorical(logits=v).entropy() for v in gen.parameters())
   opt.zero_grad(); loss.backward(); opt.step(); rec={'iteration':it,'graphs':[g.as_dict() for g in samples],'old_logp':oldlp.tolist(),'rewards':rewards,'advantages':adv.tolist(),'loss':float(loss.detach()),'kl':float(kl.detach()),'trials':outs}; records.append(rec); (ROOT/f'pair_iteration_{it}.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf-8')
 # deterministic policy graph
 best,_=gen.sample(deterministic=True); outs=[]
 for d in range(3):
  p=np.load(PARENT/f'dev{d}'/'predictions.npz',allow_pickle=True); ti=p['train_idx'].astype(int); vi=p['valid_idx'].astype(int); xa,ya=X[ti],y[ti]; xb,yb=X[vi],y[vi]
  out=worker((best.as_dict(),xa,ya,xb,yb,SEED)); gain=wmape(p['valid_pred'],yb)-np.asarray(out['wmape']); outs.append({'dev':d,'graph':best.as_dict(),'wmape_parent':wmape(p['valid_pred'],yb).tolist(),'wmape_candidate':out['wmape'],'gain_vs_parent':gain.tolist(),'both_positive':bool(np.all(gain>1e-5))});
  if not outs[-1]['both_positive']: break
 result={'schema':'model_led_grpo_pair_graph_v1','status':'COMPLETED_PARTIAL' if len(outs)<3 else 'COMPLETED_OUTER_GATE','base_selection_wmape':base.tolist(),'groups':records,'selected_graph':best.as_dict(),'outer':outs,'all_three_dual_positive':bool(len(outs)==3 and all(o['both_positive'] for o in outs)),'official_feedback_used':False,'test_labels_used':False,'candidate_zip_created':False,'source_hash':hashlib.sha256((ROOT/'predictor.py').read_bytes()).hexdigest(),'note':'Finite pair graph is from-scratch research mechanism; W07 is research_reference, not current champion.'}
 (ROOT/'PAIR_GRPO_RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); (ROOT/'PAIR_GRPO_REFLECTION.json').write_text(json.dumps({'schema':'model_led_segment_reflection_v1','method':'grpo_pair_graph_v1','status':result['status'],'decision':'STOP_IF_ANY_OUTER_FOLD_FAILS','selected_graph':best.as_dict(),'outer':outs,'why':'The generator sampled structural pair edges and shared/split topology, and group-relative gains updated its logits. No candidate ZIP is allowed without three-fold dual gate against the same-fold research parent.'},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'selected_graph':best.as_dict(),'outer':outs},ensure_ascii=False))
if __name__=='__main__': main()
