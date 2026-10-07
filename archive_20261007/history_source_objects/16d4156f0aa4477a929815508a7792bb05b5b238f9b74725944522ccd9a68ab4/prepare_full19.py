import pathlib,json,shutil,hashlib
B=pathlib.Path(r'D:\AI+钢铁2\research\20261003_until11');O=B/'line_parent_audit/full19';H=pathlib.Path(r'D:\AI+钢铁2\research\20261001_until20');O.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8'))
def ih(a):return hashlib.sha256(__import__('numpy').asarray(a,dtype='<i8').tobytes()).hexdigest()
S=H/'parent_engine/canonical/canonical_source';dest=O/'cache/source';shutil.copytree(S,dest,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','models'))
for name,src in [('common_exp_decoder.py',B/'line_history/common_exp/common_exp_decoder.py'),('fit_metric_update.py',B/'line_history/exp_diagnostics/fit_metric_update.py'),('model_common.py',B/'model_common.py'),('worker_template.py',B/'worker_template.py')]:shutil.copyfile(src,O/name)
bindings={}
for fold in ['dev0','dev1']:
 m=read(B/f'data/parents_w07/{fold}/metadata.json');w=read(B/f'data/warm_experts/{fold}/manifest.json');r=m['source_contract']['w07_recipe']
 for stage,tname in [('selection','selection_valid'),('refit','outer_valid')]:
  t=next(t for t in m['fit_trace'] if t['stage']==tname);warm=w[stage];assert t['fit_idx']==warm['fit_idx'] and t['eval_idx']==warm['query_idx'];identity=t['detail']['outer_fit']['canonical_fit']['identity'];origin=H/'cache/canonical_data/canonical_fits'/identity[:24];target=O/'cache'/identity[:24];shutil.copytree(origin/'models',target/'models',dirs_exist_ok=True);shutil.copyfile(origin/'FIT.json',target/'FIT.json')
  entries=[]
  for q in r['members']:
   if 'rebuilt_job' in q:
    e=next(e for e in warm['entries'] if e['member_id']==q['rebuilt_job']);p=target/(q['rebuilt_job']+'.pt');shutil.copyfile(e['checkpoint_path'],p);src=O/'cache/warm_distribution.py';shutil.copyfile(e['source_path'],src)
   else:p=target/'models'/('expert_'+str(q['seed'])+'.pt');src=dest/'source/product/distribution.py'
   i=q['index'];coeff=(.15/7 if i in r['roles']['base6'] else 0)+(.5/16 if i in r['roles']['top16'] else 0)
   entries.append(dict(path=str(p),sha256=sha(p),source=str(src),source_sha256=sha(src),coefficient=coeff,member=q))
  bindings[ih(warm['fit_idx'])]=dict(fold=fold,stage=stage,fit_hash=ih(warm['fit_idx']),query_hash=ih(warm['query_idx']),identity=identity,canonical_models=str(target/'models'),fit_metadata_sha256=sha(target/'FIT.json'),source=str(dest),source_sha256=read(dest/'SOURCE_MANIFEST.json'),entries=entries,shift=t['detail']['calibration_shift_minutes'],calibration_fit_hash=ih(t['detail']['calibration_fit_idx']),raw_recipe=r)
(O/'bindings.json').write_text(json.dumps(bindings,indent=2)+'\n','utf-8')
# Isolated actual worker root; only writes inside audit directory.
for n in ['dataset.npz','protocol.json']:p=O/'data'/n;p.parent.mkdir(exist_ok=True);shutil.copyfile(B/'data'/n,p)
for fold in ['dev0','dev1']:
 for n in ['predictions.npz','metadata.json']:p=O/f'data/parents_w07/{fold}/{n}';p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(B/f'data/parents_w07/{fold}/{n}',p)
print('COPIED_STAGE_BOUND_CACHE')
