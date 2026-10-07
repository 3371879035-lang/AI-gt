from __future__ import annotations
import argparse,csv,hashlib,json,os,random,sys,time
from pathlib import Path
import numpy as np, torch

def sha_bytes(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_obj(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def write(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def ident():
 import psutil; p=psutil.Process(); return {'pid':p.pid,'created':p.create_time(),'exe':p.exe(),'cmdline':p.cmdline(),'recorded_utc':time.time()}
def idhash(ids): return sha_obj([str(x) for x in ids])
def tensor_sha(x): return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def read_all(features,samples):
 with open(features,encoding='utf-8-sig',newline='') as f: fr=list(csv.DictReader(f))
 with open(samples,encoding='utf-8-sig',newline='') as f: sr={r['sample_id']:r for r in csv.DictReader(f)}
 cols=[c for c in fr[0] if c!='sample_id']; ids=[]; raw=[]; y=[]
 for r in fr:
  s=sr[r['sample_id']]; sp=int(s['spout_no'])-1; assert sp in (0,1)
  ids.append(r['sample_id']); raw.append([float(r[c]) for c in cols]+[float(sp)]); y.append([float(s['tap_iron']),float(s['tap_time_len'])])
 return {'raw22':torch.tensor(raw,dtype=torch.float32),'targets':torch.tensor(y,dtype=torch.float32),'ids':ids,'feature_names':cols+['spout_no'],'scope':'official_train_oof_strict'}
def folds(raw,seed=742):
 rng=np.random.default_rng(seed); out=[[] for _ in range(3)]
 for c in (0.,1.):
  idx=np.flatnonzero(raw[:,21].numpy()==c); rng.shuffle(idx)
  for j,i in enumerate(idx): out[j%3].append(int(i))
 return [sorted(x) for x in out]
def process_cmd():
 return {'pid':os.getpid(),'argv':sys.argv}
def metric(y,p):
 e=(p.detach().double().cpu()-y.detach().double().cpu()).abs(); w=e.sum(0)/y.detach().double().cpu().abs().sum(0)
 return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'local_score':float(100.-50.*w.sum())}
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['prepare','train','evaluate'],required=True); ap.add_argument('--features'); ap.add_argument('--samples'); ap.add_argument('--phase',required=True); ap.add_argument('--fold',type=int); ap.add_argument('--arm'); ap.add_argument('--runtime-dir'); ap.add_argument('--genotype'); ap.add_argument('--output'); ap.add_argument('--steps',type=int,default=500); a=ap.parse_args(); phase=Path(a.phase).resolve(); phase.mkdir(parents=True,exist_ok=True)
 if a.mode=='prepare':
  fit=read_all(a.features,a.samples); fs=folds(fit['raw22']); write(phase/'PREP_DRIVER.json',ident()); manifest={'schema':'oof_strict_prepared_v1','seed':742,'features_sha256':sha_bytes(a.features),'samples_sha256':sha_bytes(a.samples),'all_ids_sha256':idhash(fit['ids']),'folds':[],'query_features_read':False,'query_truth_present':False}
  for fi,hidx in enumerate(fs):
   tridx=sorted(set(range(len(fit['ids'])))-set(hidx)); fo=phase/f'fold{fi}'; fo.mkdir(exist_ok=True)
   train={'raw22':fit['raw22'][tridx],'targets':fit['targets'][tridx],'ids':[fit['ids'][i] for i in tridx],'feature_names':fit['feature_names'],'scope':f'oof_strict_fold{fi}_train'}
   heldx={'raw22':fit['raw22'][hidx],'ids':[fit['ids'][i] for i in hidx],'feature_names':fit['feature_names'],'scope':f'oof_strict_fold{fi}_held_features'}
   heldy={'targets':fit['targets'][hidx],'ids':[fit['ids'][i] for i in hidx],'scope':f'oof_strict_fold{fi}_held_labels'}
   torch.save(train,fo/'train.pt'); torch.save(heldx,fo/'held_features.pt'); torch.save(heldy,fo/'held_labels.pt')
   manifest['folds'].append({'fold':fi,'train_n':len(tridx),'held_n':len(hidx),'train_ids_sha256':idhash(train['ids']),'held_ids_sha256':idhash(heldx['ids']),'train_sha256':sha_bytes(fo/'train.pt'),'held_features_sha256':sha_bytes(fo/'held_features.pt'),'held_labels_sha256':sha_bytes(fo/'held_labels.pt')})
  write(phase/'PREPARED.json',manifest); return
 if not a.runtime_dir: raise ValueError('runtime-dir required')
 sys.path.insert(0,str(Path(a.runtime_dir).resolve())); from operator_engine import HardOperatorEngine
 from state_tools import digest as state_digest
 cfg={'seed':742,'steps':a.steps,'lr':.001,'betas':[.9,.999],'batch':128,'phase':'oof_strict_v1','fold':a.fold,'arm':a.arm}
 if a.mode=='train':
  gen=json.loads(Path(a.genotype).read_text(encoding='utf-8')); train_path=phase/f'fold{a.fold}'/'train.pt'; train=torch.load(train_path,map_location='cpu',weights_only=False)
  out=Path(a.output).resolve(); out.mkdir(parents=True,exist_ok=True); write(out/'TRAIN_DRIVER.json',ident()); bind={'scope':'oof_strict','fold':a.fold,'arm':a.arm,'train_ids_sha256':idhash(train['ids']),'held_labels_read':False,'query_features_read':False,'query_truth_present':False,'genotype_sha256':sha_bytes(a.genotype),'runtime_dir':str(Path(a.runtime_dir).resolve())}
  e=HardOperatorEngine(train,gen,cfg,bind,device='cuda',max_updates=a.steps)
  while e.step<a.steps: e.update()
  snap=e.snapshot(); torch.save(snap,out/'checkpoint.pt'); write(out/'TRAIN_COMPLETED.json',{'schema':'oof_strict_train_v1','status':'COMPLETED','fold':a.fold,'arm':a.arm,'steps':e.step,'train_metrics':e.evaluate(),'checkpoint_sha256':sha_bytes(out/'checkpoint.pt'),'genotype_sha256':sha_bytes(a.genotype),'train_sha256':sha_bytes(train_path),'held_labels_read':False,'query_features_read':False,'query_truth_present':False,'binding':bind}); return
 if a.mode=='evaluate':
  out=Path(a.output).resolve(); write(out/'EVAL_DRIVER.json',ident()); rows=[]
  for fi in range(3):
   train=torch.load(phase/f'fold{fi}'/'train.pt',map_location='cpu',weights_only=False); heldx=torch.load(phase/f'fold{fi}'/'held_features.pt',map_location='cpu',weights_only=False); heldy=torch.load(phase/f'fold{fi}'/'held_labels.pt',map_location='cpu',weights_only=False)
   for arm in ('learned_L500','fixed_product_Lpairs','fixed_spline_residual_Lpairs'):
    tr=phase/f'fold{fi}'/arm; comp=json.loads((tr/'TRAIN_COMPLETED.json').read_text()); snap=torch.load(tr/'checkpoint.pt',map_location='cpu',weights_only=False); g=json.loads((phase/'genotypes'/f'{arm}.json').read_text()); e=HardOperatorEngine(train,g,cfg|{'fold':fi,'arm':arm},comp['binding'],device='cuda',max_updates=500); e.restore(snap,500); before=state_digest(e.state()); e.model.eval()
    with torch.inference_mode(): p=e.model(heldx['raw22'].cuda()).detach().cpu()
    e.model.train(); assert before==state_digest(e.state()); m=metric(heldy['targets'],p); rows.append({'fold':fi,'arm':arm,'held_metrics':m,'prediction_sha256':tensor_sha(p),'checkpoint_sha256':sha_bytes(tr/'checkpoint.pt'),'state_preserved':True})
  agg={}
  for arm in ('learned_L500','fixed_product_Lpairs','fixed_spline_residual_Lpairs'):
   rr=[r['held_metrics'] for r in rows if r['arm']==arm]; agg[arm]={k:float(np.mean([m[k] for m in rr])) for k in ('wmape_iron','wmape_time','local_score')}; agg[arm]['fold_scores']=[m['local_score'] for m in rr]
  write(out/'OOF_COMPLETED.json',{'schema':'oof_strict_completed_v1','status':'COMPLETED_AUDITED_PENDING','rows':rows,'aggregate_held_metrics':agg,'phase_sha256':sha_obj({'phase':str(phase),'prep':sha_bytes(phase/'PREPARED.json')}),'held_labels_loaded_only_after_all_train':True,'query_features_read':False,'query_truth_present':False}); return
if __name__=='__main__': main()
