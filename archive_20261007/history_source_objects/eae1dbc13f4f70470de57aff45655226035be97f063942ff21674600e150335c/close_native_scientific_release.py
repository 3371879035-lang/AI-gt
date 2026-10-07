"""Finalize config, verify every strict canonical guard, upload only metadata.

Does not create a runtime, plan a launch, import a model, or read metric truth.
"""
import contextlib,hashlib,importlib,importlib.util,io,json,shlex,sys
from pathlib import Path
BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
OUT=BASE/'root_warm_admission_v1/scientific_live_admission_v2'; HERE=BASE/'controller_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p,h):
    p=Path(p);assert p.is_file() and not p.is_symlink() and sha(p)==h
    return json.loads(p.read_text('utf8'))
def put(name,v):
    p=OUT/name;assert not p.exists();p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return {'path':str(p),'sha256':sha(p)}
assert sys.flags.utf8_mode and sys.flags.dont_write_bytecode
final=read(BASE/'root_warm_admission_v1/scientific_final_contract_v2/ASSEMBLY_RECEIPT.json','42cedac6a87df326208b7985a0a03489fe873008f2ccb2ccfe96662d30c383f7')
config=read(OUT/'RUNTIME_CONFIG_PRE_FINAL.json','c5be02d4b2891d2e7111401d6f24928590e1425bbb63aac69de612637be33c69')
config['contract']=final['study_contract'];contract=read(config['contract']['path'],config['contract']['sha256'])
live=read(OUT/'ROOT_LIVE_ADMISSION.json','d4602d857740a0c98aa0c2fefada7ea61a5fb814ca0661b33fda8fe510544471')
sys.path.insert(0,str(HERE));n=importlib.import_module('warm_runtime_adapter')
policy=read(config['mirror_policy']['path'],config['mirror_policy']['sha256']);mirror=n.ArtifactMirror(policy);suite=n.GuardSuite(mirror,config['source_hashes'])
assert suite.schema.digest(n.runtime_projection(config,contract))==live['native_runtime_projection_sha256']
suite.schema.validate_study(contract)
controller=suite.core.AdaptationController(contract)
for scope in suite.schema.SCOPES:
    for arm in suite.schema.ARMS:suite.schema.validate_intent(controller._intent(scope,arm),contract)
assert not Path(config['run_directory']).exists()
configref=put('RUNTIME_CONFIG.json',config)
root=config['transport']['remote_root']; freeze=BASE/'root_warm_admission_v1/whole_source_freeze_v2'
files={root+'/metadata/'+name:freeze/name for name in ('FREEZE.json','MODEL_FREEZE_VIEW.json','MODEL_STUDY_VIEW.json','TRAINING_PROJECTION.json')}
files.update({root+'/metadata/ROOT_SOURCE_REVIEW.json':BASE/'root_warm_admission_v1/ROOT_WHOLE_SOURCE_REVIEW_v2.json',
    root+'/metadata/ROOT_LIVE_ADMISSION.json':OUT/'ROOT_LIVE_ADMISSION.json',root+'/metadata/PARENT_TRANSITION_ADMISSION.json':OUT/'PARENT_TRANSITION_ADMISSION.json'})
rp=Path(config['transport']['task_remote']['path']);assert sha(rp)==config['transport']['task_remote']['sha256']
spec=importlib.util.spec_from_file_location('root_live_metadata_remote',rp);r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
with contextlib.redirect_stdout(io.StringIO()):
    raw=r.run(shlex.join([config['transport']['remote_python'],'-X','utf8','-B','-']),script="import json\nfrom pathlib import Path\npaths="+repr(list(files))+"\nfor p in paths:assert not Path(p).exists(),'No final metadata overwrite'\nprint(json.dumps({'fresh_destinations':True}))\n",timeout=60)
assert json.loads(raw.decode())['fresh_destinations']
for dst,src in files.items():
    with contextlib.redirect_stdout(io.StringIO()):r.upload(src,dst)
with contextlib.redirect_stdout(io.StringIO()):
    raw=r.run(shlex.join([config['transport']['remote_python'],'-X','utf8','-B','-']),script="import hashlib,json\nfrom pathlib import Path\nfiles="+repr({d:sha(p) for d,p in files.items()})+"\nfor p,h in files.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h\nprint(json.dumps({'all_metadata_hash_exact':True,'count':len(files)}))\n",timeout=60)
remoteproof=json.loads(raw.decode());assert remoteproof['all_metadata_hash_exact']
receipt={'schema':'root_native_scientific_release_guard_v1','passed':True,'runtime_config':configref,'contract':config['contract'],
    'whole_source_freeze_sha256':contract['study_binding']['freeze_sha256'],'root_live_admission_sha256':sha(OUT/'ROOT_LIVE_ADMISSION.json'),
    'canonical_study_all_actual_source_parent_doc_gates_passed':True,'all_twelve_intents_shape_file_projection_checked':True,
    'native_runtime_projection_sha256':live['native_runtime_projection_sha256'],'remote_final_metadata':remoteproof,
    'native_runtime_constructed':False,'scientific_workers_launched':0,'actual_training_updates':0,'model_constructions':0,'query_truth_reads':0,
    'remote_query_truth_transferred':False,'next_action':'One hidden native runtime launch using this exact config and hash; never rerun completed old drivers.'}
print(json.dumps(put('ROOT_NATIVE_RELEASE_GATE.json',receipt),ensure_ascii=False))
