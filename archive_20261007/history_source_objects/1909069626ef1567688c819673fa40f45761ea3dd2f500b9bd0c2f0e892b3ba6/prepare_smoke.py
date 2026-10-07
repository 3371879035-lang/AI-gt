import pathlib,json,hashlib,shutil
B=pathlib.Path(r'D:\AI+钢铁2\research\20261003_until11');O=B/'line_parent_audit/full19'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for fold in ['dev0','dev1']:
 p=O/f'data/warm_experts/{fold}/manifest.json';p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(B/f'data/warm_experts/{fold}/manifest.json',p)
files={n:sha(O/n) for n in ['full19_decoder.py','common_exp_decoder.py','fit_metric_update.py','model_common.py','bindings.json']}
for arm in ['frozen_function','block_diagonal','cross_hidden']:
 fold='dev0';d=O/f'data/parents_w07/{fold}';m=json.loads((d/'metadata.json').read_text());j=dict(root=str(O),source_directory=str(O),source_files=files,source_hash=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),dataset_sha256=sha(O/'data/dataset.npz'),protocol_sha256=sha(O/'data/protocol.json'),parent_prediction_sha256=sha(d/'predictions.npz'),parent_metadata_sha256=sha(d/'metadata.json'),parent_recipe_hash=m['parent_recipe_hash'],requires_warm_experts=True,warm_manifest_sha256=sha(O/f'data/warm_experts/{fold}/manifest.json'),module='full19_decoder.py',fold=fold,seed=2601003,job_id='bounded_'+arm,experiment_id='ENGINEERING_ONLY_FULL19',config=dict(arm=arm,max_epochs=2,patience=2,penalty_weight=.0003));p=O/'jobs'/(j['job_id']+'.json');p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(j,indent=2),'utf-8')
print('BOUNDED_JOBS_WRITTEN_NOT_QUEUED')
