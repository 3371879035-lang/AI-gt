"""Runnable (but not started here) strict_program_dream_v12 runner.
Default invocation performs a capsule-only shape audit. Training requires --run.
"""
from __future__ import annotations
import argparse,hashlib,json,random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from search_core import SupervisedRankController,FeatureDAG,identity
from protocol import oof_observation,SCHEMA
WORKERS,THREADS,GROUP,SEED=10,2,10,20261005
REQUIRED={"schema","fit_tokens","query_tokens","fit_targets","fit_parent_oof","query_parent","fold_train_0","fold_hold_0","fold_train_1","fold_hold_1","fold_train_2","fold_hold_2"}
FORBIDDEN=("outer","test","query_y","query_target","label")
def source_hash(): return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
def load_capsule(path):
 path=Path(path)
 if path.is_dir():
  m=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
  if m.get('outer_labels_absent') is not True or m.get('query_labels','bad') is not None: raise ValueError('capsule manifest advertises labels')
  names=['fit_tokens','query_tokens','fit_targets','fit_parent_oof','query_parent']
  x,q,y,po,qp=[np.load(path/f'{k}.npy',allow_pickle=False) for k in names]
 else:
  z=np.load(path,allow_pickle=False); keys=set(z.files); bad=[k for k in keys if any(v in k.lower() for v in FORBIDDEN)]
  if bad: raise ValueError(f'forbidden fields: {bad}')
  if keys!=REQUIRED: raise ValueError(f'capsule keys mismatch; missing={sorted(REQUIRED-keys)} extra={sorted(keys-REQUIRED)}')
  if z['schema'].reshape(-1).tolist()!=[SCHEMA]: raise ValueError('capsule schema')
  x,q,y,po,qp=[np.asarray(z[k]) for k in ('fit_tokens','query_tokens','fit_targets','fit_parent_oof','query_parent')]
 if x.ndim!=2 or q.ndim!=2 or q.shape[1]!=x.shape[1] or y.shape!=(len(x),2) or po.shape!=y.shape or qp.shape!=(len(q),2): raise ValueError('capsule shapes')
 folds=[]
 for j in range(3):
  if path.is_dir(): tr=np.load(path/f'fold_train_{j}.npy',allow_pickle=False).astype(np.int64); h=np.load(path/f'fold_hold_{j}.npy',allow_pickle=False).astype(np.int64)
  else: tr=np.asarray(z[f'fold_train_{j}'],dtype=np.int64); h=np.asarray(z[f'fold_hold_{j}'],dtype=np.int64)
  if len(set(tr.tolist())&set(h.tolist())) or np.any(tr<0) or np.any(h<0) or np.any(tr>=len(x)) or np.any(h>=len(x)): raise ValueError('fold index')
  folds.append((tr,h))
 if sorted(np.concatenate([h for _,h in folds]).tolist())!=list(range(len(x))): raise ValueError('OOF coverage')
 return {'fit_tokens':x.astype('float32'),'query_tokens':q.astype('float32'),'fit_targets':y.astype('float32'),'fit_parent_oof':po.astype('float32'),'query_parent':qp.astype('float32'),'folds':folds}
def _build_net(spec,n):
 import torch
 from torch import nn
 act=nn.SiLU if spec['head']['activation']=='silu' else nn.Tanh; w=spec['head']['width']; dep=spec['head']['depth']
 def b(out):
  z=[nn.Linear(n,w),act()]
  for _ in range(dep-1): z += [nn.Linear(w,w),act()]
  z += [nn.Linear(w,out)]; return nn.Sequential(*z)
 return b(2) if spec['head']['kind']=='shared' else nn.ModuleList([b(1),b(1)])
def _forward(net,kind,x):
 import torch
 return net(x) if kind=='shared' else torch.cat([m(x) for m in net],1)
def train_fold(a):
 spec,xtr,ytr,ptr,xev,pev,seed,steps,job=a
 import torch
 from torch import nn
 torch.set_num_threads(THREADS); np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
 if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); dag=FeatureDAG(spec); atr=dag.fit_transform(xtr); aev=dag.transform_query(xev)
 y=torch.tensor(np.log(np.maximum(ytr,1e-5)),dtype=torch.float32,device=dev); p=torch.tensor(np.log(np.maximum(ptr,1e-5)),dtype=torch.float32,device=dev); t=torch.tensor(atr,dtype=torch.float32,device=dev)
 net=_build_net(spec,atr.shape[1]).to(dev); opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.002); delta=y-p
 for _ in range(steps):
  opt.zero_grad(set_to_none=True); corr=.03*torch.tanh(_forward(net,spec['head']['kind'],t)); loss=nn.functional.smooth_l1_loss(corr,delta)+.01*corr.square().mean(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),3); opt.step()
 with torch.inference_mode():
  q=torch.tensor(aev,dtype=torch.float32,device=dev); lp=torch.tensor(np.log(np.maximum(pev,1e-5)),dtype=torch.float32,device=dev); pred=torch.exp(torch.clamp(lp+.03*torch.tanh(_forward(net,spec['head']['kind'],q)),-3,8)).cpu().numpy()
 out=Path(job); out.mkdir(parents=True,exist_ok=True); torch.save({'model':net.state_dict(),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'spec':spec,'dag_statistics':dag.statistics,'steps':steps,'source_sha256':source_hash()},out/'checkpoint.pt'); return pred
def run_candidate(spec,cap,seed,run,cid,steps):
 return [train_fold((spec,cap['fit_tokens'][tr],cap['fit_targets'][tr],cap['fit_parent_oof'][tr],cap['fit_tokens'][h],cap['fit_parent_oof'][h],seed+k,steps,run/f'candidate_{cid:02d}'/f'fold_{k}')) for k,(tr,h) in enumerate(cap['folds'])]
def dry_check(path):
 c=load_capsule(path); return {'status':'DRY_CAPSULE_OK','schema':SCHEMA,'n_fit':len(c['fit_tokens']),'n_query':len(c['query_tokens']),'n_features':c['fit_tokens'].shape[1],'inner_folds':3,'query_labels_loaded':False,'workers':WORKERS,'threads_per_worker':THREADS,'effective_threads':20}
def run(path,out,segments=4,steps=80):
 cap=load_capsule(path); out=Path(out); out.mkdir(parents=True,exist_ok=True); ctrl=SupervisedRankController(out.name,cap['fit_tokens'].shape[1],SEED); mp=get_context('spawn')
 for seg in range(segments):
  specs,trc=ctrl.propose(group=GROUP); rows=[]
  with ProcessPoolExecutor(max_workers=WORKERS,mp_context=mp) as ex:
   fut=[ex.submit(run_candidate,s,cap,SEED+seg*1000+j,out,j,steps) for j,s in enumerate(specs)]
   for s,f in zip(specs,fut):
    pred=f.result(); rows.append(oof_observation(world_id=out.name,spec=s,fold_truth=[cap['fit_targets'][h] for _,h in cap['folds']],fold_pred=pred,fold_parent=[cap['fit_parent_oof'][h] for _,h in cap['folds']],n_inputs=cap['fit_tokens'].shape[1]))
  policy='rank_greedy'
  policy_path=Path(__file__).with_name('DREAM_RSI_REPLAY_POLICY_SELECTION_V12.json')
  if policy_path.exists():
   try: policy=json.loads(policy_path.read_text(encoding='utf-8')).get('selected_policy','rank_greedy')
   except Exception: policy='rank_greedy'
  if policy=='dual_balance': chosen=max(rows,key=lambda r:min(r['mean_gain']))
  elif policy=='iron_pref': chosen=max(rows,key=lambda r:(r['mean_gain'][0]+min(r['mean_gain']))/2)
  elif policy=='time_pref': chosen=max(rows,key=lambda r:(r['mean_gain'][1]+min(r['mean_gain']))/2)
  else: chosen=max(rows,key=lambda r:r['utility'])
  up=ctrl.observe([chosen]); up['post_logits']=ctrl.logits(trc['proposal_pool']).tolist(); (out/f'segment_{seg:02d}.json').write_text(json.dumps({'segment':seg,'proposal':trc,'update':up,'observations':rows,'revealed_to_controller':[chosen],'policy':policy},indent=2)); ctrl.save(out/'controller_state.json')
 best=max(ctrl.history,key=lambda r:r['utility']); qp=train_fold((best['spec'],cap['fit_tokens'],cap['fit_targets'],cap['fit_parent_oof'],cap['query_tokens'],cap['query_parent'],SEED+99001,steps,out/'selected_full')); np.save(out/'query_prediction.npy',qp)
 (out/'RESULT.json').write_text(json.dumps({'schema':'strict_program_dream_result_v13','status':'RESEARCH_ONLY_NO_OUTER_SCORE','selected':best,'outer_gain':None,'official_score':None,'query_predictions_only':True,'query_prediction_path':'query_prediction.npy','source_sha256':source_hash()},indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('--capsule',required=True); ap.add_argument('--out'); ap.add_argument('--run',action='store_true'); ap.add_argument('--segments',type=int,default=4); ap.add_argument('--steps',type=int,default=80); a=ap.parse_args()
 if not a.run: print(json.dumps(dry_check(a.capsule),indent=2))
 else:
  if not a.out: raise SystemExit('--out required with --run')
  run(a.capsule,a.out,a.segments,a.steps)
