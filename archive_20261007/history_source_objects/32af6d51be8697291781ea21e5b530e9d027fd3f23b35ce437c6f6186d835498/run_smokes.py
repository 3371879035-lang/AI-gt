import pathlib,json,hashlib,subprocess
O=pathlib.Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files={n:sha(O/n) for n in ['world_decoder.py','paired_decoder.py','full19_decoder.py','common_exp_decoder.py','fit_metric_update.py','model_common.py','bindings.json','world_bindings.json','component_hashes.json']}
for fold in ['dev0','dev1']:
 for arm in ['frozen_world','learned_world']:
  d=O/f'data/parents_w07/{fold}';m=json.loads((d/'metadata.json').read_text());j=dict(root=str(O),source_directory=str(O),source_files=files,source_hash=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),dataset_sha256=sha(O/'data/dataset.npz'),protocol_sha256=sha(O/'data/protocol.json'),parent_prediction_sha256=sha(d/'predictions.npz'),parent_metadata_sha256=sha(d/'metadata.json'),parent_recipe_hash=m['parent_recipe_hash'],requires_warm_experts=True,warm_manifest_sha256=sha(O/f'data/warm_experts/{fold}/manifest.json'),module='world_decoder.py',fold=fold,seed=2601003,job_id='bounded_'+fold+'_'+arm,experiment_id='ENGINEERING_ONLY_TEACHER_WORLD_SERVING',config=dict(arm=arm,max_epochs=2,patience=2,penalty_weight=.0003));p=O/'jobs'/(j['job_id']+'.json');p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(j,indent=2),'utf-8')
for fold in ['dev0','dev1']:
 for arm in ['frozen_world','learned_world']:subprocess.run([r'D:\python\python.exe','-X','utf8','-B',str(O/'worker_template.py'),'--job',str(O/'jobs'/('bounded_'+fold+'_'+arm+'.json'))],check=True)
