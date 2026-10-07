"""Runnable (but not started here) strict_program_dream_v12 runner.
Default invocation performs a capsule-only shape audit. Training requires --run.
"""
from __future__ import annotations
import argparse,hashlib,json,random,os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from search_core import SupervisedRankController,FeatureDAG,identity
from protocol import oof_observation,SCHEMA
from replay_v14 import initial_state,select_action,transition,state_hash
WORKERS=int(os.environ.get('STRICT_WORKERS','10')); THREADS=int(os.environ.get('STRICT_THREADS','2')); GROUP=10; SEED=20261005
# The prior v12-v17 line bounded log correction at 0.03.  The fit-only
# residuals reach about 0.17, so that bound clips the target before learning.
# Keep a finite, predeclared bound while making the new line capable of
# representing the observed correction regime.
CORRECTION_BOUND=0.08
GATE_INIT_BIAS=-4.0
REQUIRED={"schema","fit_tokens","query_tokens","fit_targets","fit_parent_oof","query_parent","fold_train_0","fold_hold_0","fold_train_1","fold_hold_1","fold_train_2","fold_hold_2"}
FORBIDDEN=("outer","test","query_y","query_target","label")
def source_hashes():
 out={}
 for name in ('runner.py','search_core.py','protocol.py','replay_v14.py'):
  p=Path(__file__).with_name(name)
  out[name]=hashlib.sha256(p.read_bytes()).hexdigest()
 return out
def source_hash(): return source_hashes()['runner.py']
def source_bundle_hash(): return hashlib.sha256(json.dumps(source_hashes(), sort_keys=True).encode('utf-8')).hexdigest()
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
def _build_net(spec,n,gate=False):
 import torch
 from torch import nn
 act=nn.SiLU if spec['head']['activation']=='silu' else nn.Tanh; w=spec['head']['width']; dep=spec['head']['depth']
 def b(out):
  z=[nn.Linear(n,w),act()]
  for _ in range(dep-1): z += [nn.Linear(w,w),act()]
  last=nn.Linear(w,out)
  # Main correction is identity at step zero. The gate starts nearly closed
  # and is learned from fit-only evidence, making correction row-specific.
  nn.init.zeros_(last.weight); nn.init.constant_(last.bias,GATE_INIT_BIAS if gate else 0.0)
  z += [last]; return nn.Sequential(*z)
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
 # Expose the parent level explicitly; standardize only with FIT statistics.
 pltr=np.log(np.maximum(ptr,1e-5)); ple=np.log(np.maximum(pev,1e-5)); pmu=pltr.mean(0,keepdims=True); psd=np.maximum(pltr.std(0,keepdims=True),1e-5)
 atr=np.c_[atr,(pltr-pmu)/psd].astype(np.float32); aev=np.c_[aev,(ple-pmu)/psd].astype(np.float32)
 y=torch.tensor(np.asarray(ytr),dtype=torch.float32,device=dev); lp=torch.tensor(pltr,dtype=torch.float32,device=dev); t=torch.tensor(atr,dtype=torch.float32,device=dev)
 den=y.abs().sum(0).clamp_min(1e-6); net=_build_net(spec,atr.shape[1]).to(dev); gate_net=_build_net(spec,atr.shape[1],gate=True).to(dev); opt=torch.optim.AdamW(list(net.parameters())+list(gate_net.parameters()),lr=.0015,weight_decay=.002)
 delta=torch.log(torch.clamp(y,min=1e-5))-lp
 for _ in range(steps):
  opt.zero_grad(set_to_none=True); raw=CORRECTION_BOUND*torch.tanh(_forward(net,spec['head']['kind'],t)); gate=torch.sigmoid(_forward(gate_net,spec['head']['kind'],t)); corr=raw*gate; pred=torch.exp(torch.clamp(lp+corr,-3,8));
  physical=(pred-y).abs().sum(0).div(den).mean(); logfit=nn.functional.smooth_l1_loss(corr,delta,beta=.05); loss=.5*physical+.5*logfit+.002*corr.square().mean()+.0005*gate.mean(); loss.backward(); nn.utils.clip_grad_norm_(list(net.parameters())+list(gate_net.parameters()),3); opt.step()
 with torch.inference_mode():
  q=torch.tensor(aev,dtype=torch.float32,device=dev); lq=torch.tensor(ple,dtype=torch.float32,device=dev); qcorr=CORRECTION_BOUND*torch.tanh(_forward(net,spec['head']['kind'],q))*torch.sigmoid(_forward(gate_net,spec['head']['kind'],q)); pred=torch.exp(torch.clamp(lq+qcorr,-3,8)).cpu().numpy()
 out=Path(job); out.mkdir(parents=True,exist_ok=True); torch.save({'model':net.state_dict(),'gate_model':gate_net.state_dict(),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'spec':spec,'dag_statistics':dag.statistics,'steps':steps,'source_sha256':source_hash(),'source_hashes':source_hashes(),'correction_bound':CORRECTION_BOUND,'gate_init_bias':GATE_INIT_BIAS},out/'checkpoint.pt'); return pred
def run_candidate(spec,cap,seed,run,cid,steps):
 return [train_fold((spec,cap['fit_tokens'][tr],cap['fit_targets'][tr],cap['fit_parent_oof'][tr],cap['fit_tokens'][h],cap['fit_parent_oof'][h],seed+k,steps,run/f'candidate_{cid:02d}'/f'fold_{k}')) for k,(tr,h) in enumerate(cap['folds'])]
def dry_check(path):
 c=load_capsule(path); return {'status':'DRY_CAPSULE_OK','schema':SCHEMA,'n_fit':len(c['fit_tokens']),'n_query':len(c['query_tokens']),'n_features':c['fit_tokens'].shape[1],'inner_folds':3,'query_labels_loaded':False,'workers':WORKERS,'threads_per_worker':THREADS,'effective_threads':WORKERS*THREADS,'replay_policy':'POLICY_SELECTION_TRUSTGATE_V1.json','unknown_actions_fabricated':False,'correction_bound':CORRECTION_BOUND,'gate_init_bias':GATE_INIT_BIAS,'loss':'physical_l1_plus_log_smoothl1'}
def run(path,out,segments=4,steps=80):
 cap=load_capsule(path); out=Path(out); out.mkdir(parents=True,exist_ok=True); ctrl=SupervisedRankController(out.name,cap['fit_tokens'].shape[1],SEED); mp=get_context('spawn')
 replay_state=initial_state(out.name); replay_path=Path(__file__).with_name('POLICY_SELECTION_TRUSTGATE_V1.json'); policy='rank_greedy'; selected_history=[]
 if replay_path.exists():
  try: policy=json.loads(replay_path.read_text(encoding='utf-8')).get('selected_policy','rank_greedy')
  except Exception: policy='rank_greedy'
 for seg in range(segments):
  specs,trc=ctrl.propose(group=GROUP); rows=[]
  with ProcessPoolExecutor(max_workers=WORKERS,mp_context=mp) as ex:
   fut=[ex.submit(run_candidate,s,cap,SEED+seg*1000+j,out,j,steps) for j,s in enumerate(specs)]
   for s,f in zip(specs,fut):
    pred=f.result(); rows.append(oof_observation(world_id=out.name,spec=s,fold_truth=[cap['fit_targets'][h] for _,h in cap['folds']],fold_pred=pred,fold_parent=[cap['fit_parent_oof'][h] for _,h in cap['folds']],n_inputs=cap['fit_tokens'].shape[1]))
  for row in rows:
   row['action_id']=__import__('replay_v14').spec_id(row['spec']); row['op_signature']=__import__('replay_v14').op_signature(row['spec']); row['structural_cost']=__import__('replay_v14').structural_cost(row['spec'])
  before=state_hash(replay_state); chosen=select_action(rows,policy,replay_state); replay_state,tr=transition(replay_state,chosen,'<online>',source_bundle_hash(),[r['action_id'] for r in rows])
  selected_history.append(chosen); up=ctrl.observe([chosen]); up['post_logits']=ctrl.logits(trc['proposal_pool']).tolist(); (out/f'segment_{seg:02d}.json').write_text(json.dumps({'segment':seg,'proposal':trc,'update':up,'observations':rows,'revealed_to_controller':[chosen],'policy':policy,'replay_state_before_hash':before,'replay_state_after_hash':replay_state['state_hash'],'selected_action_id':chosen['action_id'],'unknown_actions':[],'replay_transition':tr},indent=2)); ctrl.save(out/'controller_state.json'); (out/'replay_state.json').write_text(json.dumps(replay_state,indent=2),encoding='utf-8')
 if not selected_history: raise RuntimeError('no selected replay action')
 if policy=='dual_worst': best=max(selected_history,key=lambda r:min(r['mean_gain']))
 elif policy=='balanced': best=max(selected_history,key=lambda r:min(r['mean_gain'])+0.25*sum(r['mean_gain'])/2)
 elif policy=='cost_aware': best=max(selected_history,key=lambda r:min(r['mean_gain'])-1e-5*r.get('structural_cost',0.0))
 else: best=max(selected_history,key=lambda r:r['utility'])
 qp=train_fold((best['spec'],cap['fit_tokens'],cap['fit_targets'],cap['fit_parent_oof'],cap['query_tokens'],cap['query_parent'],SEED+99001,steps,out/'selected_full')); np.save(out/'query_prediction.npy',qp)
 (out/'RESULT.json').write_text(json.dumps({'schema':'strict_program_trustgate_result_v1','status':'RESEARCH_ONLY_NO_OUTER_SCORE','selected':best,'outer_gain':None,'official_score':None,'query_predictions_only':True,'query_prediction_path':'query_prediction.npy','source_sha256':source_hash(),'source_hashes':source_hashes(),'replay_policy':policy,'replay_state':replay_state,'unknown_actions_fabricated':False,'correction_bound':CORRECTION_BOUND,'gate_init_bias':GATE_INIT_BIAS,'loss':'physical_l1_plus_log_smoothl1','history_context_binding':'V12_SEGMENT_ONLY_NO_REPLAY_STATE_HASH'},indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('--capsule',required=True); ap.add_argument('--out'); ap.add_argument('--run',action='store_true'); ap.add_argument('--segments',type=int,default=4); ap.add_argument('--steps',type=int,default=80); a=ap.parse_args()
 if not a.run: print(json.dumps(dry_check(a.capsule),indent=2))
 else:
  if not a.out: raise SystemExit('--out required with --run')
  run(a.capsule,a.out,a.segments,a.steps)
