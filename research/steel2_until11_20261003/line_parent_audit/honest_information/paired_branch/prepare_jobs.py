import pathlib,json,hashlib
O=pathlib.Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
source={n:sha(O/n) for n in ['paired_decoder.py','full19_decoder.py','common_exp_decoder.py','fit_metric_update.py','model_common.py','bindings.json']}
component_hashes={p.name:sha(p) for p in O.glob('*_fit_components.npz')};(O/'component_hashes.json').write_text(json.dumps(component_hashes,indent=2),'utf-8');source['component_hashes.json']=sha(O/'component_hashes.json')
for fold in ['dev0','dev1']:
 for arm in ['frozen','in_fit','oof']:
  d=O/f'data/parents_w07/{fold}';m=json.loads((d/'metadata.json').read_text());j=dict(root=str(O),source_directory=str(O),source_files=source,source_hash=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest(),dataset_sha256=sha(O/'data/dataset.npz'),protocol_sha256=sha(O/'data/protocol.json'),parent_prediction_sha256=sha(d/'predictions.npz'),parent_metadata_sha256=sha(d/'metadata.json'),parent_recipe_hash=m['parent_recipe_hash'],requires_warm_experts=True,warm_manifest_sha256=sha(O/f'data/warm_experts/{fold}/manifest.json'),module='paired_decoder.py',fold=fold,seed=2601003,job_id='smoke_'+fold+'_'+arm,experiment_id='ENGINEERING_ONLY_PAIRED_BOUNDARY',config=dict(arm=arm,max_epochs=2,patience=2,penalty_weight=.0003));p=O/'jobs'/(j['job_id']+'.json');p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(j,indent=2),'utf-8')
