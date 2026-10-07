import pathlib,shutil,json,hashlib
B=pathlib.Path(r'D:\AI+钢铁2\research\20261003_until11');P=B/'line_parent_audit/honest_information/paired_branch';O=P.parent/'teacher_world';H=pathlib.Path(r'D:\AI+钢铁2\research\20261001_until20');O.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text('utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for n in ['cache','data']:shutil.copytree(P/n,O/n,dirs_exist_ok=True)
for n in ['model_common.py','common_exp_decoder.py','full19_decoder.py','fit_metric_update.py','worker_template.py','paired_decoder.py','component_hashes.json']:shutil.copyfile(P/n,O/n)
for p in P.glob('*_fit_components.npz'):shutil.copyfile(p,O/p.name)
bind=(P/'bindings.json').read_text().replace(str(P).replace('\\','\\\\'),str(O).replace('\\','\\\\'));(O/'bindings.json').write_text(bind,'utf-8');bindings=read(O/'bindings.json');worlds={}
for key,b in bindings.items():
 meta=read(B/f"data/parents_w07/{b['fold']}/metadata.json");prefix='selection_train_oof/' if b['stage']=='selection' else 'outer_train_oof/';parts=[]
 for t in meta['fit_trace']:
  if not t['stage'].startswith(prefix):continue
  cm=t['detail']['outer_fit']['canonical_fit'];d=H/'cache/canonical_data/canonical_fits'/cm['identity'][:24];dest=O/'cache'/cm['identity'][:24];shutil.copytree(d/'models',dest/'models',dirs_exist_ok=True);shutil.copyfile(d/'FIT.json',dest/'FIT.json');w=dict(b);w.update(identity=cm['identity'],canonical_models=str(dest/'models'),fit_metadata_sha256=sha(dest/'FIT.json'),shift=t['detail']['calibration_shift_minutes'],teacher_fit_idx=t['fit_idx'],teacher_hold_idx=t['eval_idx'],entries=[])
  for e in b['entries']:
   q=e['member'];i=q['index'];new=dict(e)
   if 'rebuilt_job' in q:
    mm=next(m for m in t['detail']['outer_fit']['members'] if m['job']['id']==q['rebuilt_job']);origin=H/'cache/w07_members'/mm['identity'][:24];info=read(origin/'MODEL.json');assert info['fit_idx']==t['fit_idx'] and info['job']==b['raw_recipe']['jobs'][q['rebuilt_job']] and not info['evaluation_labels_used'];target=dest/(q['rebuilt_job']+'.pt');shutil.copyfile(origin/'weights.pt',target);assert sha(target)==mm['weights_sha256'];new.update(path=str(target),sha256=sha(target))
   else:target=dest/'models'/('expert_'+str(q['seed'])+'.pt');new.update(path=str(target),sha256=sha(target))
   w['entries'].append(new)
  parts.append(w)
 assert len(parts)==3;worlds[key]=parts
(O/'world_bindings.json').write_text(json.dumps(worlds,indent=2)+'\n','utf-8')
