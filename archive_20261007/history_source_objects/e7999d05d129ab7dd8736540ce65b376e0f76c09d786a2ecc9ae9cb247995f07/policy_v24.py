"""Dream-RSI v24: learn an exploration policy from completed experiment replay.

The policy is fitted only to sealed fold outcomes already present in history;
it proposes a finite structural grammar, then the proposed graphs are freshly
trained on the current fit folds and scored by the external hold scorer.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, random, time, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

V23=Path(__file__).parents[1]/'model_dream_structure_v23'; sys.path.insert(0,str(V23))
from train_v23 import GRAMMAR, train_one, wmape, sha_file

def encode(spec):
    cats=[('transform',['base','pair','nonlinear']),('edge_family',['local','process']),('head',['shared','split','contrast']),('width',[32,64,128,256]),('lr',[3e-4,8e-4])]
    o=[]
    for k,vals in cats:
        o += [1.0 if spec[k]==v else 0.0 for v in vals]
    return o

class Policy(nn.Module):
    def __init__(self,d): super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
    def forward(self,x): return self.net(x)

def load_history(path):
    h=json.loads(Path(path).read_text(encoding='utf-8')); rows=[]
    for result in h['results']:
        for r in result['all_rows']:
            rows.append({'spec':r['spec'],'gain':r['gain'],'action_id':r.get('action_id'),'source_result':result['name']})
    if not rows: raise ValueError('empty replay history')
    return rows

def dream_select(rows, seed, steps=200, device='cuda'):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dv=torch.device(device if device and (device!='cuda' or torch.cuda.is_available()) else 'cpu')
    x=torch.tensor(np.asarray([encode(r['spec']) for r in rows],np.float32),device=dv); y=torch.tensor(np.asarray([r['gain'] for r in rows],np.float32),device=dv)
    p=Policy(x.shape[1]).to(dv); opt=torch.optim.AdamW(p.parameters(),lr=.01,weight_decay=1e-3)
    for _ in range(steps):
        pred=p(x); loss=((pred-y)**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    allx=torch.tensor(np.asarray([encode(s) for s in GRAMMAR],np.float32),device=dv); pred=p(allx).detach().cpu().numpy()
    seen={json.dumps(r['spec'],sort_keys=True) for r in rows}; ranked=[]
    for i,s in enumerate(GRAMMAR):
        novelty=0.00002 if json.dumps(s,sort_keys=True) not in seen else 0.0
        ranked.append((float(pred[i].mean()+novelty),i,s,pred[i].tolist()))
    ranked.sort(reverse=True,key=lambda z:z[0]); chosen=[]; used=set()
    for score,i,s,pr in ranked:
        k=json.dumps(s,sort_keys=True)
        if k in used: continue
        used.add(k); chosen.append({'spec':copy.deepcopy(s),'predicted_gain':pr,'dream_score':score,'source':'replay_policy'} )
        if len(chosen)>=6: break
    return p,chosen,{'replay_rows':len(rows),'replay_source_results':sorted({r['source_result'] for r in rows}),'policy_steps':steps,'grammar_size':len(GRAMMAR),'seen_specs':len(seen),'policy_device':str(dv)}

def run(caps,history,out,seed,epochs,device):
    z=np.load(caps,allow_pickle=False); X=z['X_fit'].astype(np.float32); y=z['y_fit'].astype(np.float32); p=z['parent_fit_oof'].astype(np.float32)
    folds=[(z[f'fold_train_{i}'].astype(int),z[f'fold_hold_{i}'].astype(int)) for i in range(3)]
    rows=load_history(history); policy,actions,meta=dream_select(rows,seed,device=device)
    out.mkdir(parents=True,exist_ok=True); torch.save({'model':policy.state_dict(),'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()},out/'POLICY_CHECKPOINT.pt')
    (out/'DREAM_REPLAY_SELECTION.json').write_text(json.dumps({'schema':'dream_rsi_replay_policy_v24_selection','history_sha256':sha_file(history),'caps_sha256':sha_file(caps),'actions':actions,**meta},ensure_ascii=False,indent=2),encoding='utf-8')
    selected=[]; started=time.time()
    for ai,a in enumerate(actions):
        fr=[]
        for fi,(tr,ho) in enumerate(folds):
            fd=out/f'action_{ai:02d}'/f'fold_{fi:02d}'; pred,runmeta=train_one(X[tr],y[tr],p[tr],X[ho],p[ho],a['spec'],seed+ai*100+fi,epochs,device,fd)
            g=(wmape(p[ho],y[ho])-wmape(pred,y[ho])).tolist(); fr.append({'fold':fi,'gain':g,'candidate_wmape':wmape(pred,y[ho]).tolist(),'parent_wmape':wmape(p[ho],y[ho]).tolist(),'fit_rows':tr.tolist(),'holdout_rows':ho.tolist(),'hold_labels_passed_to_train':False,'meta':runmeta})
        g=np.mean([f['gain'] for f in fr],0).tolist(); selected.append({**a,'observed':True,'gain':g,'folds':fr,'feedback_source_round':'replay_policy_v24'})
    best=max(selected,key=lambda r:float(np.mean(r['gain']))) if selected else None
    res={'schema':'dream_rsi_replay_policy_v24_result','status':'COMPLETED_RESEARCH_ONLY','source_sha256':sha_file(Path(__file__)),'caps_sha256':sha_file(caps),'history_sha256':sha_file(history),'device':device,'elapsed_seconds':time.time()-started,'actions':selected,'best':best,'all_three_dual_positive':bool(best and np.all(np.asarray(best['gain'])>1e-5)),'candidate_zip_created':False,'official_score':None}
    (out/'RESULT.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8'); return res

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--caps',type=Path,required=True); ap.add_argument('--history',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--seed',type=int,default=251005); ap.add_argument('--epochs',type=int,default=120); ap.add_argument('--device',default='cuda'); a=ap.parse_args(); print(json.dumps(run(a.caps,a.history,a.out,a.seed,a.epochs,a.device),ensure_ascii=False,indent=2))
if __name__=='__main__': main()
