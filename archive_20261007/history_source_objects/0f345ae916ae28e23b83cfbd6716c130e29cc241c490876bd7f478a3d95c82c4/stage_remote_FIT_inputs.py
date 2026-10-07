"""Verify and copy six existing own GPU parents into a new FIT-only input root."""
from pathlib import Path, PurePosixPath
import importlib.util, hashlib, json, sys

BASE=Path(__file__).resolve().parent.parent
OLD=BASE.parent/'feature_contrastive_v1'
MIRROR=OLD/'controller_v1/runtime_research_d13b0266d6154b1c8ba590b6c1661970/mirror'
REMOTE=PurePosixPath('/home/ubuntu/ai_gt_gpu_20261003/feature_contrastive_v1_research_v1')
DEST='/home/ubuntu/ai_gt_gpu_20261003/warm_adaptation_engineering_root_v1'
PROPOSAL='3927c8b94ad26a80c06514f209b9a5c107e7e4755a1ecb19ade636edc71e5699'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
require(sys.flags.utf8_mode and sys.flags.dont_write_bytecode,'UTF8 no bytecode')
pp=BASE/'MODEL_SELECTED_FOLLOWUP_MECHANISM_PROPOSAL.json'
require(sha(pp)==PROPOSAL,'Exact selected proposal')
proposal=json.loads(pp.read_text('utf-8-sig'));records=[]
for b in proposal['warm_parent_boundaries']:
    cp=Path(b['local_terminal_checkpoint']['path'])
    require(cp.resolve().is_relative_to(MIRROR.resolve()) and sha(cp)==b['local_terminal_checkpoint']['sha256'],'Exact own mirrored parent')
    rel=cp.relative_to(MIRROR).as_posix()
    records.append(dict(scope=b['scope'],parent_arm=b['parent_arm'],
        inputs={'PARENT.pt':{'path':str(REMOTE/rel),'sha256':b['local_terminal_checkpoint']['sha256']},
        'features.pt':{'path':str(REMOTE/'stage_capsules'/b['scope']/'head/features.pt'),'sha256':b['original_scope_binding']['FIT_features_sha256']},
        'targets.pt':{'path':str(REMOTE/'stage_capsules'/b['scope']/'head/targets.pt'),'sha256':b['original_scope_binding']['FIT_targets_sha256']}}))
plan=dict(schema='root_warm_FIT_only_remote_input_copy_plan_v1',proposal_sha256=PROPOSAL,source_root=str(REMOTE),
    output_root=DEST,records=records,optimizer_updates=0,query_features_or_truth_copied=False)
out=BASE/'root_warm_admission_v1'/'REMOTE_FIT_INPUT_STAGING_RECEIPT.json'
require(not out.exists(),'No input staging replay')
helper=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003\remote.py')
require(sha(helper)=='65031b1cdadfdf43fbee092c83b20cbef3579c490bbe9ff6f37b9b4562804bf2','Validated task SSH helper')
spec=importlib.util.spec_from_file_location('own_transport',helper);transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
remote_script='''import pathlib,hashlib,json,shutil,platform,subprocess
plan=json.loads(PLAN)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
root=pathlib.Path(plan['source_root']).resolve();dst=pathlib.Path(plan['output_root'])
assert root.is_dir() and not root.is_symlink() and not dst.exists()
verified=[]
for r in plan['records']:
    for name,ref in r['inputs'].items():
        p=pathlib.Path(ref['path']);assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root) and sha(p)==ref['sha256']
dst.mkdir(parents=True,exist_ok=False)
for r in plan['records']:
    target=dst/'FIT_inputs'/(r['scope']+'__'+r['parent_arm']);target.mkdir(parents=True,exist_ok=False)
    refs={}
    for name,ref in r['inputs'].items():
        p=target/name;shutil.copyfile(ref['path'],p);assert sha(p)==ref['sha256'];refs[name]={'path':str(p),'sha256':sha(p)}
    assert {p.name for p in target.iterdir()}=={'PARENT.pt','features.pt','targets.pt'}
    verified.append({'scope':r['scope'],'parent_arm':r['parent_arm'],'inputs':refs})
import torch,numpy,psutil
result={'schema':'root_warm_FIT_only_remote_inputs_prepared_v1','passed':True,'proposal_sha256':plan['proposal_sha256'],
    'root':str(dst),'records':verified,'files_copied':18,'query_features_or_truth_copied':False,'model_constructed':False,
    'optimizer_updates':0,'GPU_initialized':torch.cuda.is_initialized(),
    'runtime':{'python':platform.python_version(),'torch':torch.__version__,'numpy':numpy.__version__,'torch_cuda_runtime':torch.version.cuda},
    'aggregate_resources':{'available_RAM_bytes':psutil.virtual_memory().available,'logical_CPU_count':psutil.cpu_count(),
    'GPU':subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,utilization.gpu,memory.used,memory.total','--format=csv,noheader'],text=True).strip()}}
p=dst/'PREPARED_INPUTS.json';p.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\\n',encoding='utf8')
result['receipt']={'path':str(p),'sha256':sha(p)}
print(json.dumps(result,ensure_ascii=False))
'''.replace('PLAN',repr(json.dumps(plan,ensure_ascii=False)))
raw=transport.run('/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B -',script=remote_script,timeout=60)
remote=json.loads(raw.decode('utf8'));require(remote['passed'] and not remote['GPU_initialized'] and remote['optimizer_updates']==0,'Input stage only')
value=dict(schema='root_warm_FIT_input_staging_local_receipt_v1',plan=plan,remote_result=remote,
    helper_sha256=sha(helper),orchestrator_sha256=sha(Path(__file__)),new_scientific_training=False)
out.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({'path':str(out),'sha256':sha(out),'input_files':18,'training_updates':0},ensure_ascii=False))
