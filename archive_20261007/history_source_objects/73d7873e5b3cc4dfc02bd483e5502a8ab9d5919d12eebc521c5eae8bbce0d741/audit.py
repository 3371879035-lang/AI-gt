import json, hashlib, math, random, sys
from pathlib import Path
import numpy as np, torch
ROOT=Path('/home/ubuntu/ai_gt_gpu_20261003/e235_orthogonal_probe_20261004')
POOF=Path('/home/ubuntu/ai_gt_gpu_20261003/cj_om_v1/phase/parents_w07')
OUT=Path('/home/ubuntu/ai_gt_gpu_20261003/noise_weighted_e235_v1')
sys.path.insert(0,str(ROOT))
from warm_sharpness import JointExperts
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def finite_obj(x):
 if isinstance(x,torch.Tensor): return bool(torch.isfinite(x).all().item())
 if isinstance(x,np.ndarray): return bool(np.isfinite(x).all())
 if isinstance(x,dict): return all(finite_obj(v) for v in x.values())
 if isinstance(x,(list,tuple)): return all(finite_obj(v) for v in x)
 if isinstance(x,(float,int)): return math.isfinite(float(x))
 return True
def model_for(fold):
 base=JointExperts.load(str(ROOT/f'model_{fold}.pt'))
 for expert in base.network.experts:
  for p in expert.parameters(): p.requires_grad_(False)
 base.network.cuda(); base.anchor_network.cuda()
 return base
def decode_eval(fold,st):
 base=model_for(fold)
 miss,unexpected=base.network.load_state_dict(st['model'],strict=False)
 if miss or unexpected: raise RuntimeError(f'load mismatch miss={miss} unexpected={unexpected}')
 trainable=[p for p in base.network.parameters() if p.requires_grad]
 opt=torch.optim.AdamW(trainable,lr=.0003,weight_decay=0.); opt.load_state_dict(st['optimizer'])
 ds=np.load(ROOT/'dataset.npz',allow_pickle=True); par=np.load(POOF/fold/'predictions.npz',allow_pickle=True)
 valid=par['valid_idx'].astype(int); n=min(16,len(valid)); x=ds['X'][valid[:n]]; parent=par['valid_pred'][:n].copy()
 with torch.inference_mode():
  ins=[a.cuda() for a in base.network.inputs(x)]; anc=base.anchor_network.values(ins)
  d=base.network.delta(ins,anc,float(ds['y'][par['train_idx'].astype(int),1].mean()))
  pred=parent.copy(); pred[:,1]+=d.detach().cpu().numpy()
 if not np.isfinite(pred).all(): raise RuntimeError('nonfinite decoded prediction')
 npg=np.random.default_rng(); npg.bit_generator.state=st['numpy_rng']
 random.setstate(st['python_rng']); torch.set_rng_state(st['torch_rng']); torch.cuda.set_rng_state_all(st['cuda_rng'])
 return {'missing':miss,'unexpected':unexpected,'trainable_params':len(trainable),'optimizer_state_entries':len(opt.state),'decoded_rows':int(pred.shape[0]),'decoded_shape':list(pred.shape),'decoded_finite':bool(np.isfinite(pred).all())}
def main():
 result=json.loads((OUT/'RESULT.json').read_text())
 report={'schema':'noise_weighted_e235_audit_v1','status':'COMPLETED','result_status':result.get('status'),'checkpoint_checks':[],'pair_checks':[],'source_checks':{},'gate':{}}
 for n,expected in result['source_hashes'].items():
  p=ROOT/n; got=sha(p); report['source_checks'][n]={'expected':expected,'actual':got,'match':got==expected}
 for f,expected in result['parent_oof_hashes'].items():
  p=POOF/f/'predictions.npz'; got=sha(p); report['source_checks'][f'/parents_w07/{f}/predictions.npz']={'expected':expected,'actual':got,'match':got==expected}
 by={}
 for row in result['rows']:
  method=row['method']; fold=row['fold']; step=int(row['step']); p=OUT/f'{method}_{fold}_step{step:04d}.pt'; got=sha(p); st=torch.load(p,map_location='cpu',weights_only=False)
  dec=decode_eval(fold,st); required=['model','optimizer','numpy_rng','python_rng','torch_rng','cuda_rng']; presence={k:(k in st) for k in required}; finite=finite_obj(st['model']) and finite_obj(st['optimizer'])
  rowrep={'key':f'{method}/{fold}/step{step:04d}','path':str(p),'expected_sha256':row['checkpoint_sha256'],'actual_sha256':got,'sha_match':got==row['checkpoint_sha256'],'schema':st.get('schema'),'identity_match':(st.get('fold')==fold and st.get('method')==method and int(st.get('step'))==step),'required_state_presence':presence,'all_required_present':all(presence.values()),'model_optimizer_finite':finite,'decode':dec}
  report['checkpoint_checks'].append(rowrep); by[(method,fold,step)]=st
 for fold in ('dev0','dev1','dev2'):
  for method in ('weighted_huber','unweighted_control'):
   a=by[(method,fold,0)]['model']; b=by[(method,fold,1)]['model']; keys=sorted(set(a)|set(b)); changed=[]; expmax=0.; totalmax=0.
   for k in keys:
    if k not in a or k not in b: changed.append(k); continue
    da=(a[k].float()-b[k].float()).abs(); m=float(da.max().item()) if da.numel() else 0.; totalmax=max(totalmax,m)
    if m>0: changed.append(k)
    if k.startswith('experts.'): expmax=max(expmax,m)
   train_keys=[k for k in changed if not k.startswith('experts.')]
   report['pair_checks'].append({'method':method,'fold':fold,'expert_max_abs_diff':expmax,'all_model_max_abs_diff':totalmax,'changed_model_keys':len(changed),'changed_expert_keys':len([k for k in changed if k.startswith('experts.')]),'changed_nonexpert_keys':len(train_keys),'coupling_only':expmax==0.})
 all_hash=all(x['sha_match'] for x in report['checkpoint_checks']); all_src=all(x['match'] for x in report['source_checks'].values()); all_pres=all(x['all_required_present'] for x in report['checkpoint_checks']); all_dec=all(x['decode']['decoded_finite'] and not x['decode']['missing'] and not x['decode']['unexpected'] for x in report['checkpoint_checks']); coupling=all(x['coupling_only'] for x in report['pair_checks'])
 report['gate']={'all_checkpoint_hashes_match':all_hash,'all_source_hashes_match':all_src,'all_state_keys_present':all_pres,'all_decode_loads_finite':all_dec,'all_pairs_coupling_only':coupling,'query_truth_present':result['query_truth_present'],'original689_read':result['original689_read'],'audit_valid':all_hash and all_src and all_pres and all_dec and coupling and not result['query_truth_present'] and not result['original689_read']}
 (OUT/'AUDIT.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()


