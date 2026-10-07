"""V7 raw-feature residual Dream line.

The candidate family learns fit-only corrections from official 22-column inputs
and the frozen parent, with nested inner feedback driving a finite architecture
policy. Outer labels are read only by this main-process scorer after workers
finish. No test/query labels or external weights are used.
"""
from __future__ import annotations
import hashlib, json, os, random, time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("MKL_NUM_THREADS", "2")
WORKERS, THREADS = 10, 2
STEPS, GROUP, MAX_SEG = 700, 4, 4
SEED = 20261005
DATA = Path(r"D:\AI+钢铁2\research\20261002_until22\data\dataset.npz")
CAPS = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\gpu_ctes_inputs")
OUT = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\gpu_rank_residual_v8_runs")
SOURCE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest(); DATA_SHA = hashlib.sha256(DATA.read_bytes()).hexdigest()
ARCHES = [{"feat": f, "hidden": h, "head": hd, "nonlin": nl} for f in range(4) for h in (32,64) for hd in ("shared","split") for nl in ("silu","gelu")][:16]

def wmape(p,y): return np.abs(p-y).sum(0)/np.maximum(np.abs(y).sum(0),1e-12)
def split3(n,seed):
 a=np.arange(n); np.random.default_rng(seed).shuffle(a); return np.array_split(a,3)

def feats(x, code, ref=None):
 """Fit-local empirical rank coordinates; robust to raw feature scale drift."""
 x=np.asarray(x,np.float32)
 if ref is None: ref=np.sort(x,axis=0)
 z=np.empty_like(x,dtype=np.float32)
 for j in range(x.shape[1]):
  z[:,j]=2.0*(np.searchsorted(ref[:,j],x[:,j],side='right')/max(len(ref)-1,1)) - 1.0
 if code==0:return z,ref
 d=np.diff(z,axis=1)
 if code==1:return d,ref
 if code==2:return np.concatenate([z,z*np.abs(z)],1),ref
 return np.concatenate([z,d,z*np.abs(z)],1),ref

def worker(args):
 spec,xtr,ytr,ptr,xq,pq,seed,steps,job=args
 import torch
 from torch import nn
 torch.set_num_threads(THREADS); np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 atr,ref=feats(xtr,spec['feat']); aq,_,=feats(xq,spec['feat'],ref)
 atr=torch.tensor(atr,dtype=torch.float32,device=dev); aq=torch.tensor(aq,dtype=torch.float32,device=dev)
 y=torch.tensor(np.log(np.maximum(ytr,1e-5)),dtype=torch.float32,device=dev); pl=torch.tensor(np.log(np.maximum(ptr,1e-5)),dtype=torch.float32,device=dev); qpl=torch.tensor(np.log(np.maximum(pq,1e-5)),dtype=torch.float32,device=dev)
 h=int(spec['hidden']); inp=atr.shape[1]; act=nn.SiLU if spec['nonlin']=='silu' else nn.GELU
 if spec['head']=='shared':
  net=nn.Sequential(nn.Linear(inp,h),act(),nn.Linear(h,h),act(),nn.Linear(h,2))
 else:
  net=nn.ModuleList([nn.Sequential(nn.Linear(inp,h),act(),nn.Linear(h,h),act(),nn.Linear(h,1)) for _ in range(2)])
 net=net.to(dev); opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.002); tar=y-pl; curve=[]
 for step in range(int(steps)):
  opt.zero_grad(set_to_none=True); raw=net(atr) if spec['head']=='shared' else torch.cat([m(atr) for m in net],1); c=.025*torch.tanh(raw); loss=nn.functional.smooth_l1_loss(c,tar)+.01*c.square().mean(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),3.0); opt.step()
  if step in (0,int(steps)-1):curve.append({'step':step,'loss':float(loss.detach())})
 with torch.inference_mode(): raw=net(aq) if spec['head']=='shared' else torch.cat([m(aq) for m in net],1); pred=torch.exp(torch.clamp(qpl+.025*torch.tanh(raw),-3,8)).cpu().numpy()
 d=Path(job); d.mkdir(parents=True,exist_ok=True); torch.save({'model':net.state_dict(),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'spec':spec,'steps':steps,'source_sha256':SOURCE_SHA,'data_sha256':DATA_SHA,'rank_reference':ref},d/'checkpoint.pt'); np.save(d/'prediction.npy',pred)
 return {'pred':pred,'job':str(d),'curve':curve,'spec':spec}

def run_dev(dev,X,Y,cap,run):
 a=cap['a'].astype(int); vi=cap['vi'].astype(int); ti=cap['ti'].astype(int); pa=cap['pa']; pv=cap['pv']; parts=split3(len(a),SEED+dev); tried=set(); logits=np.zeros(len(ARCHES),float); timeline=[]; best=None; fail=0
 with ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context('spawn')) as pool:
  for seg in range(MAX_SEG):
   avail=[i for i in range(len(ARCHES)) if i not in tried]; rng=np.random.default_rng(SEED+9000*dev+seg); noise=rng.normal(0,1e-4,len(avail)); scores=logits[avail]+noise; order=np.argsort(-scores); chosen=[avail[j] for j in order[:min(GROUP,len(avail))]]; tried.update(chosen); hold=parts[seg%3]; tr=np.concatenate([p for j,p in enumerate(parts) if j!=seg%3]); tasks=[(ARCHES[i],X[a[tr]],Y[a[tr]],pa[tr],X[a[hold]],pa[hold],SEED+dev*10000+seg*100+j,STEPS,run/f'dev{dev}'/f'seg_{seg:02d}'/f'arch_{i:02d}') for j,i in enumerate(chosen)]; rows=list(pool.map(worker,tasks)); trials=[]
   for i,z in zip(chosen,rows):
    g=wmape(pa[hold],Y[a[hold]])-wmape(z['pred'],Y[a[hold]]); r=float(np.min(g)+.25*np.mean(g)); trials.append({'arch_id':i,'spec':ARCHES[i],'inner_gain':g.tolist(),'reward':r,'job':z['job']})
   rs=np.array([r['reward'] for r in trials]); logits[chosen]+=0.15*(rs-rs.mean()); br=max(trials,key=lambda r:r['reward']); best=br if best is None or br['reward']>best['reward'] else best; dual=bool(np.all(np.asarray(br['inner_gain'])>1e-6)); fail=0 if dual else fail+1; decision='deepen' if dual else ('branch' if fail<4 else 'stop'); rec={'segment':seg,'chosen':chosen,'trials':trials,'decision':decision,'failed_segments':fail,'policy_logits':logits.tolist(),'previous_reward':float(rs.max())}; timeline.append(rec); (run/f'dev{dev}'/f'seg_{seg:02d}.json').write_text(json.dumps(rec,indent=2))
   if decision=='stop':break
 # retrain selected graph on all outer-train and score outer-valid only after workers exit
 if best is None: raise RuntimeError('no selected architecture')
 z=worker((best['spec'],X[ti],Y[ti],cap['pt'],X[vi],pv,SEED+80000+dev,STEPS,run/f'dev{dev}'/'outer_arch'))
 base=wmape(pv,Y[vi]); out=wmape(z['pred'],Y[vi]); gain=base-out
 return {'dev':dev,'selected':best,'outer_parent_wmape':base.tolist(),'outer_candidate_wmape':out.tolist(),'outer_gain':gain.tolist(),'both_positive':bool(np.all(gain>1e-6)),'segments':len(timeline),'failed_segments':fail,'source_sha256':SOURCE_SHA}

def main():
 z=np.load(DATA); X=z['X'].astype(np.float32); Y=z['y'].astype(np.float32); run=OUT/('run_'+time.strftime('%Y%m%d_%H%M%S')); run.mkdir(parents=True,exist_ok=True); (run/'FREEZE.json').write_text(json.dumps({'schema':'rank_residual_dream_freeze_v8','source_sha256':SOURCE_SHA,'data_sha256':DATA_SHA,'workers':WORKERS,'threads_per_worker':THREADS,'effective_threads':20,'architecture_count':len(ARCHES),'outer_valid_labels_in_workers':False,'test_labels_used':False,'official_feedback_used':False,'external_pretrained_used':False,'candidate_zip_created':False},indent=2)); caps={};
 for d in range(3): q=np.load(CAPS/f'dev{d}.npz'); caps[d]={k:q[k] for k in q.files}
 res=[run_dev(d,X,Y,caps[d],run) for d in range(3)]; ok=all(r['both_positive'] for r in res); out={'schema':'rank_residual_dream_result_v8','status':'COMPLETED_DUAL_GATE' if ok else 'COMPLETED_RESEARCH_ONLY_NO_GATE','results':res,'all_three_dual_positive':ok,'candidate_zip_created':False,'official_score':None,'source_sha256':SOURCE_SHA,'data_sha256':DATA_SHA}; (run/'RESULT.json').write_text(json.dumps(out,indent=2)); print(json.dumps({'status':out['status'],'run':str(run),'outer_gain':[r['outer_gain'] for r in res]},indent=2),flush=True)
if __name__=='__main__':main()
