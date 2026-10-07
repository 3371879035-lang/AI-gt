"""V9 model-generated feature-program Dream search.

The policy does not choose from a hand-written list of complete networks. It
generates three-token feature programs from an audited expression grammar,
updates token logits from held-out dual-target feedback, and saves the policy
state used to generate the next segment. Programs are fit-local and outer
validation remains blind until worker completion.
"""
from __future__ import annotations
import hashlib,json,os,random,time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS','2'); os.environ.setdefault('MKL_NUM_THREADS','2')
WORKERS,THREADS,STEPS,GROUP,MAX_SEG=10,2,650,4,4; SEED=20261005
DATA=Path(r'D:\AI+钢铁2\research\20261002_until22\data\dataset.npz'); CAPS=Path(r'D:\AI+钢铁4\research\overnight_cpu_20261005\gpu_ctes_inputs'); OUT=Path(r'D:\AI+钢铁4\research\overnight_cpu_20261005\gpu_feature_program_v11_runs'); POOL_PATH=Path(r'D:\AI+钢铁4\research\overnight_cpu_20261005\V10_PROGRAM_REPLAY_POOL.json')
SOURCE_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(); DATA_SHA=hashlib.sha256(DATA.read_bytes()).hexdigest()
OPS=[('raw',j) for j in range(22)]+[('diff',j,j+1) for j in range(21)]+[('ratio',j,j+1) for j in range(21)]+[('log',j) for j in range(22)]+[('sum',j,j+1) for j in range(21)]+[('prod',j,j+1) for j in range(21)]+[('absdiff',j,j+1) for j in range(21)]
ARCHES=[{'hidden':h,'head':head,'activation':act} for h in (32,64) for head in ('shared','split') for act in ('silu','gelu') for _ in range(2)]
def wmape(p,y):return np.abs(p-y).sum(0)/np.maximum(np.abs(y).sum(0),1e-12)
def split3(n,seed):
 a=np.arange(n);np.random.default_rng(seed).shuffle(a);return np.array_split(a,3)
def eval_expr(x,op,ref):
 kind=op[0]; eps=1e-3
 if kind=='raw':z=x[:,op[1]]
 elif kind=='diff':z=x[:,op[1]]-x[:,op[2]]
 elif kind=='ratio':z=x[:,op[1]]/(np.abs(x[:,op[2]])+eps)
 elif kind=='sum':z=x[:,op[1]]+x[:,op[2]]
 elif kind=='prod':z=np.tanh(x[:,op[1]]*x[:,op[2]]/10.0)
 elif kind=='absdiff':z=np.abs(x[:,op[1]]-x[:,op[2]])
 else:z=np.sign(x[:,op[1]])*np.log1p(np.abs(x[:,op[1]]))
 return np.clip(np.nan_to_num(z,nan=0.0,posinf=20.0,neginf=-20.0),-20,20)
def make_features(x,program,ref):
 a=np.stack([eval_expr(x,o,ref) for o in program],1).astype(np.float32); mu=a.mean(0);sd=a.std(0)+1e-5
 return (a-mu)/sd,mu,sd
def worker(args):
 spec,program,xtr,ytr,ptr,xq,pq,seed,steps,job=args
 import torch
 from torch import nn
 torch.set_num_threads(THREADS);np.random.seed(seed);random.seed(seed);torch.manual_seed(seed);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 atr,mu,sd=make_features(xtr,program,xtr); aq0=np.stack([eval_expr(xq,o,xtr) for o in program],1).astype(np.float32); aq=(aq0-mu)/sd
 t=torch.tensor(atr,dtype=torch.float32,device=dev);q=torch.tensor(aq,dtype=torch.float32,device=dev); y=torch.tensor(np.log(np.maximum(ytr,1e-5)),dtype=torch.float32,device=dev);pl=torch.tensor(np.log(np.maximum(ptr,1e-5)),dtype=torch.float32,device=dev);qpl=torch.tensor(np.log(np.maximum(pq,1e-5)),dtype=torch.float32,device=dev)
 h=spec['hidden'];act=nn.SiLU if spec['activation']=='silu' else nn.GELU
 if spec['head']=='shared':net=nn.Sequential(nn.Linear(t.shape[1],h),act(),nn.Linear(h,h),act(),nn.Linear(h,2))
 else:net=nn.ModuleList([nn.Sequential(nn.Linear(t.shape[1],h),act(),nn.Linear(h,h),act(),nn.Linear(h,1)) for _ in range(2)])
 net=net.to(dev);opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.002);tar=y-pl;curve=[]
 for st in range(steps):
  opt.zero_grad(set_to_none=True);raw=net(t) if spec['head']=='shared' else torch.cat([m(t) for m in net],1);c=.03*torch.tanh(raw);loss=nn.functional.smooth_l1_loss(c,tar)+.01*c.square().mean();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()
  if st in (0,steps-1):curve.append({'step':st,'loss':float(loss.detach())})
 with torch.inference_mode():raw=net(q) if spec['head']=='shared' else torch.cat([m(q) for m in net],1);pred=torch.exp(torch.clamp(qpl+.03*torch.tanh(raw),-3,8)).cpu().numpy()
 d=Path(job);d.mkdir(parents=True,exist_ok=True);torch.save({'model':net.state_dict(),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'spec':spec,'program':program,'steps':steps,'source_sha256':SOURCE_SHA,'data_sha256':DATA_SHA},d/'checkpoint.pt');np.save(d/'prediction.npy',pred);return {'pred':pred,'job':str(d),'curve':curve,'program':program,'spec':spec}
PROGRAM_POOL=[]
def dream_program(base1, base2, logits, rng):
 # Recombine two replayed worlds, then mutate 1-2 positions under learned token logits.
 if base1 is None: base1=[OPS[int(rng.integers(len(OPS)))] for _ in range(3)]
 if base2 is None: base2=base1
 ops=[base1[k] if rng.random()<0.5 else base2[k] for k in range(3)]
 for k in rng.choice(3,size=int(rng.integers(1,3)),replace=False):
  w=logits-np.max(logits); prob=np.exp(w)/np.exp(w).sum(); ops[int(k)]=OPS[int(rng.choice(len(OPS),p=prob))]
 return ops
def run_dev(dev,X,Y,cap,run):
 a=cap['a'].astype(int);vi=cap['vi'].astype(int);ti=cap['ti'].astype(int);pa=cap['pa'];pv=cap['pv'];parts=split3(len(a),SEED+dev);logits=np.zeros(len(OPS),float);tried=[];best=None;fail=0
 with ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context('spawn')) as pool:
  for seg in range(MAX_SEG):
   rng=np.random.default_rng(SEED+7000*dev+seg); pool_sorted=sorted(PROGRAM_POOL,key=lambda r:r.get('reward',-1e9),reverse=True); bases=[r.get('program') for r in pool_sorted[:max(8, min(24,len(pool_sorted)))] if r.get('program')]; programs=[dream_program(bases[int(rng.integers(len(bases)))] if bases else None, bases[int(rng.integers(len(bases)))] if bases else None, logits, rng) for _ in range(GROUP)]; chosen_actions=sorted({OPS.index(tuple(op)) for pr in programs for op in pr}); hold=parts[seg%3];tr=np.concatenate([p for j,p in enumerate(parts) if j!=seg%3])
   tasks=[(ARCHES[(seg*GROUP+j)%len(ARCHES)],programs[j],X[a[tr]],Y[a[tr]],pa[tr],X[a[hold]],pa[hold],SEED+dev*10000+seg*100+j,STEPS,run/f'dev{dev}'/f'seg_{seg:02d}'/f'cand_{j:02d}') for j in range(GROUP)];rows=list(pool.map(worker,tasks));trials=[]
   for j,z in enumerate(rows):g=wmape(pa[hold],Y[a[hold]])-wmape(z['pred'],Y[a[hold]]);r=float(np.min(g)+.25*np.mean(g));trials.append({'candidate':j,'program':z['program'],'spec':z['spec'],'inner_gain':g.tolist(),'reward':r,'job':z['job']});
   rs=np.array([r['reward'] for r in trials]);
   for i in chosen_actions:logits[i]+=0.2*(float(rs.max())-float(rs.mean()))*np.tanh(float(rs.max())/1e-3)
   b=max(trials,key=lambda r:r['reward']);best=b if best is None or b['reward']>best['reward'] else best;dual=bool(np.all(np.asarray(b['inner_gain'])>1e-6));fail=0 if dual else fail+1;decision='deepen' if dual else ('branch' if fail<4 else 'stop');rec={'segment':seg,'program_actions':chosen_actions,'program_pool_size':len(PROGRAM_POOL),'programs':programs,'trials':trials,'decision':decision,'failed_segments':fail,'policy_logits':logits.tolist(),'previous_reward':float(rs.max())};(run/f'dev{dev}'/f'seg_{seg:02d}.json').write_text(json.dumps(rec,indent=2));
   if decision=='stop':break
 z=worker((best['spec'],best['program'],X[ti],Y[ti],cap['pt'],X[vi],pv,SEED+80000+dev,STEPS,run/f'dev{dev}'/'outer'));base=wmape(pv,Y[vi]);out=wmape(z['pred'],Y[vi]);gain=base-out;return {'dev':dev,'selected':best,'outer_parent_wmape':base.tolist(),'outer_candidate_wmape':out.tolist(),'outer_gain':gain.tolist(),'both_positive':bool(np.all(gain>1e-6)),'segments':MAX_SEG,'failed_segments':fail,'source_sha256':SOURCE_SHA}
def main():
 z=np.load(DATA);X=z['X'].astype(np.float32);Y=z['y'].astype(np.float32); global PROGRAM_POOL; PROGRAM_POOL=json.loads(POOL_PATH.read_text(encoding='utf-8')).get('programs',[]) if POOL_PATH.exists() else []; run=OUT/('run_'+time.strftime('%Y%m%d_%H%M%S'));run.mkdir(parents=True,exist_ok=True);(run/'FREEZE.json').write_text(json.dumps({'schema':'feature_program_dream_freeze_v11','source_sha256':SOURCE_SHA,'data_sha256':DATA_SHA,'workers':WORKERS,'threads_per_worker':THREADS,'effective_threads':20,'expression_ops':len(OPS),'model_generates_programs':True,'outer_valid_labels_in_workers':False,'test_labels_used':False,'candidate_zip_created':False},indent=2));caps={}
 for d in range(3):q=np.load(CAPS/f'dev{d}.npz');caps[d]={k:q[k] for k in q.files}
 res=[run_dev(d,X,Y,caps[d],run) for d in range(3)];ok=all(r['both_positive'] for r in res);out={'schema':'feature_program_dream_result_v11','status':'COMPLETED_DUAL_GATE' if ok else 'COMPLETED_RESEARCH_ONLY_NO_GATE','results':res,'all_three_dual_positive':ok,'candidate_zip_created':False,'official_score':None,'source_sha256':SOURCE_SHA,'data_sha256':DATA_SHA};(run/'RESULT.json').write_text(json.dumps(out,indent=2));print(json.dumps({'status':out['status'],'run':str(run),'outer_gain':[r['outer_gain'] for r in res]},indent=2),flush=True)
if __name__=='__main__':main()
