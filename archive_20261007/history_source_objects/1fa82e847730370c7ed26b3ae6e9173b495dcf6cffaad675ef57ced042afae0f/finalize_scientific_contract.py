"""Finalize exact approved local contract/config without constructing a runtime."""
from pathlib import Path
import hashlib,json,sys
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;OUT=HERE/'scientific_freeze_v1'
sys.path.insert(0,str(BASE/'controller_v1'))
from control_schema import validate_study
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,v):
 assert not p.exists()
 with p.open('x',encoding='utf-8',newline='\n') as f:f.write(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 return ref(p)
freeze=OUT/'FREEZE.json';assert sha(freeze)=='676684084b421be144cbab91e3daa8e637bf794f26e86ca850dcc8e360c17eab'
admission=OUT/'ROOT_LIVE_ADMISSION.json'
assert sha(admission)=='cf9d5a247195ea6cbb427a684a32f2c16f945b2ad28885a5df55a5d9e2bc155e'
root=read(admission);assert root['live_launch_authorized'] and not root['simulation_only']
contract=read(OUT/'STUDY_CONTRACT_DRAFT.json');contract.pop('draft_not_admitted')
contract['root_live_admission']=ref(admission)
assert contract['study_binding']==root['study_binding']
assert contract['policy_source_sha256']==sha(BASE/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json')
validate_study(contract)
contract_ref=write(OUT/'STUDY_CONTRACT.json',contract)
config=read(OUT/'RUNTIME_CONFIG_DRAFT.json');config.pop('draft_not_admitted');config['contract']=contract_ref
assert config['native_source_hashes']==root['native_source_hashes']
for name,value in dict(config['source_hashes'],**config['native_source_hashes']).items():assert sha(BASE/'controller_v1'/name)==value
assert config['transport']['remote_python']=='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'
assert config['transport']['remote_freeze']==contract['stage_capsules']['repeat_f0_inner']['ssl']['path'].split('/stage_capsules/')[0]+'/FREEZE.json'
assert not Path(config['run_directory']).exists()
config_ref=write(OUT/'RUNTIME_CONFIG.json',config)
result=dict(schema='feature_formal_contract_config_delivery_v1',at_utc=datetime.now(timezone.utc).isoformat(),
 formal_contract=contract_ref,formal_runtime_config=config_ref,source_freeze=ref(freeze),root_live_admission=ref(admission),
 study_binding=contract['study_binding'],local_schema_hash_guard_passed=True,
 actual_sources_match_final_root_admission=True,source_capsules_or_freeze_modified=False,
 scientific_native_launched=False,runtime_constructed=False,SSH_executed=False,query_truth_read=False,
 source_sha256=sha(__file__))
receipt=write(OUT/'FORMAL_CONTRACT_CONFIG_DELIVERY.json',result)
print(json.dumps(dict(delivery=receipt,contract=contract_ref,config=config_ref),ensure_ascii=False))
