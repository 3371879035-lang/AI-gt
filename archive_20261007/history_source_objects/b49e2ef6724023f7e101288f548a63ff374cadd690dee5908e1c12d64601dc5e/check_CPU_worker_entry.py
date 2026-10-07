"""One bounded actual-FIT zero-update CLI and separate saved audit; no CUDA/truth."""
import argparse,ast,datetime,hashlib,json,platform,subprocess,sys,uuid
from pathlib import Path
BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
PY=Path(r'D:\python\python.exe')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def put(p,x):
    assert not p.exists();p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return {'path':str(p),'sha256':sha(p)}
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
assert sys.flags.dont_write_bytecode and sys.flags.utf8_mode
parser=argparse.ArgumentParser();parser.add_argument('--assembly',required=True);parser.add_argument('--assembly-sha256',required=True);args=parser.parse_args()
assembly=Path(args.assembly);assert sha(assembly)==args.assembly_sha256;a=read(assembly)
out=BASE/'stage_runtime_v1'/('CPU_cli_check_'+uuid.uuid4().hex);out.mkdir()
key='repeat_f0_inner__marginal_ssl_frozen';cap=Path(a['capsules'][key+'__training']['path'])
for name,h in a['source_hashes'].items():
    assert sha(cap/name)==h;ast.parse((cap/name).read_text('utf-8'))
import torch,numpy as np
assert not torch.cuda.is_initialized()
env=put(out/'CPU_ENVIRONMENT.json',{'schema':'warm_adaptation_environment_contract_v1',
 'runtime':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'torch_cuda_runtime':torch.version.cuda,
 'platform':sys.platform,'threads':2,'interop_threads':1,'deterministic_algorithms':True},
 'CPU_engineering_only':True,'CUDA_initialized':False})
authority=put(out/'CPU_ZERO_UPDATE_SOURCE_AUTHORITY.json',{'schema':'owner_bounded_CPU_zero_update_source_check_v1','passed':True,
 'source_hashes':a['source_hashes'],'mode':'cpu_zero_update','max_updates':0,'research_updates':0,
 'reviewer':'/root/gpu_next_structure_scout','meaning':'Actual source bytes and AST checked; Root separately reviewed mathematical core. This is no live/scientific/CUDA authority.'})
binding={'proposal_sha256':a['proposal_sha256'],'model_bundle_sha256':a['model_bundle_sha256'],'source_bundle_sha256':a['source_bundle_sha256'],
 'environment_sha256':env['sha256'],'old_root_closure_sha256':'59ac6481648c86c1bc231e7ac2125d3b532bfc2b891fcf5be15f53073cdb3ca2',
 'old_source_freeze_sha256':'676684084b421be144cbab91e3daa8e637bf794f26e86ca850dcc8e360c17eab',
 'raw_coordinate_amendment_sha256':'04ef3a782073c6b993af44a115e5a12b69831e120811e1a422492c1728e74c45','freeze_sha256':None}
i={'schema':'warm_adaptation_engineering_request_v1','mode':'cpu_zero_update','research_updates_admitted':0,
 'source_hashes':a['source_hashes'],'engineering_authority':authority,'simulation_only':False,
 'chain_id':'repeat_f0_inner__marginal_tether','scope':'repeat_f0_inner','arm':'marginal_tether','stage':'supervised_adaptation',
 'seed':a['parent_bindings'][key]['seed'],'study_binding':binding,'scope_binding':a['scopes']['repeat_f0_inner'],
 'parent_binding':a['parent_bindings'][key],'initial_state_binding':a['CPU_initial_state_bindings'][key],
 'stage_capsule':a['capsules'][key+'__training'],'audit_capsule':a['capsules'][key+'__audit'],'environment_contract':env,
 'threads':2,'start_step':0,'target_step':0,'checkpoint_points':[0],'output_dir':str(out/'worker')}
intent=put(out/'ENGINEERING_REQUEST.json',i)
cmd=[str(PY),'-X','utf8','-B',str(cap/'research_worker.py'),'--engineering-request',intent['path'],'--engineering-request-sha256',intent['sha256']]
started=datetime.datetime.now(datetime.timezone.utc).isoformat()
with (out/'worker.stdout').open('w',encoding='utf8') as stdout,(out/'worker.stderr').open('w',encoding='utf8') as stderr:
    code=subprocess.run(cmd,stdout=stdout,stderr=stderr).returncode
if code:
    put(out/'FAILED.json',{'passed':False,'stage':'new_worker_entry','exit_code':code,'optimizer_updates':0,'backward_calls':0,'automatic_retry':False,'model_negative':False});sys.exit(code)
result=out/'worker/RESULT.json';r=read(result);assert r['optimizer_steps']==r['backward_calls']==r['stage_completed_steps']==0
req=put(out/'AUDIT_REQUEST.json',{'schema':'warm_adaptation_saved_audit_request_v1','intent':intent,
 'worker_receipt':{'path':str(result),'sha256':sha(result)},'output_dir':str(out/'fresh_audit')})
auditcap=Path(i['audit_capsule']['path'])
cmd=[str(PY),'-X','utf8','-B',str(auditcap/'saved_audit.py'),'--request',req['path'],'--request-sha256',req['sha256'],'--engineering']
with (out/'audit.stdout').open('w',encoding='utf8') as stdout,(out/'audit.stderr').open('w',encoding='utf8') as stderr:
    code=subprocess.run(cmd,stdout=stdout,stderr=stderr).returncode
if code:
    put(out/'FAILED.json',{'passed':False,'stage':'new_fresh_saved_audit','exit_code':code,'optimizer_updates':0,'backward_calls':0,'automatic_retry':False,'model_negative':False});sys.exit(code)
ar=read(out/'fresh_audit/AUDIT.json');assert ar['passed'] and ar['optimizer_updates']==ar['backward_calls']==0
assert ar['identity']['pid']!=r['identity']['pid']
ref=put(out/'CPU_PIPELINE_GATE.json',{'schema':'warm_adaptation_actual_CPU_zero_update_pipeline_gate_v1','passed':True,'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'started_at_utc':started,'source_hashes':a['source_hashes'],'source_bundle_sha256':a['source_bundle_sha256'],'model_bundle_sha256':a['model_bundle_sha256'],
 'assembly_sha256':sha(assembly),
 'environment_contract':env,'engineering_request':intent,'worker_result':{'path':str(result),'sha256':sha(result)},
 'fresh_saved_audit':{'path':str(out/'fresh_audit/AUDIT.json'),'sha256':sha(out/'fresh_audit/AUDIT.json')},
 'actual_FIT_optimizer_updates':0,'actual_FIT_backward_calls':0,'query_truth_reads':0,'CUDA_initialized':False,
 'fresh_worker_and_audit_processes':2,'source_or_frozen_model_mutation':False,'not_a_scientific_or_CUDA_gate':True})
print(json.dumps(ref,ensure_ascii=False))
