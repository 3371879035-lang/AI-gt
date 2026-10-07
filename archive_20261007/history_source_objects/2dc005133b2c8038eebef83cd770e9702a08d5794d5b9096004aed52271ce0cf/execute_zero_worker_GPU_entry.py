"""Execute one explicitly zero-operation GPU worker construction and fresh audit."""
import contextlib, datetime, hashlib, importlib.util, io, json, shlex, sys
from pathlib import Path, PurePosixPath
BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
ROOT='/home/ubuntu/ai_gt_gpu_20261003/warm_adaptation_research_v1'
PY='/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python'
OUT=BASE/'root_warm_admission_v1/zero_worker_GPU_entry_v2'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p,h):
    p=Path(p);assert p.is_file() and not p.is_symlink() and sha(p)==h
    return json.loads(p.read_text('utf-8-sig'))
def put(name,value):
    p=OUT/name;assert not p.exists();p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return {'path':str(p),'sha256':sha(p)}
assert sys.flags.utf8_mode and sys.flags.dont_write_bytecode and not OUT.exists();OUT.mkdir()
facts=read(BASE/'stage_runtime_v1/production_source_inputs_v2/SOURCE_REVIEW_INPUTS.json','c5a6215ff25ee5133f4ef70388d21868a73ae0d9891081d1516b3ce667dbc7b8')
c=read(facts['contract_base']['path'],facts['contract_base']['sha256'])
g=read(BASE/'root_warm_admission_v1/ROOT_ACTUAL_CUDA_ENGINEERING_GATE.json','a6d3d75d2ede4f94cb769c685427d0fad5187e44757d505dce30e2262abbf761')
assert g['passed'] and g['actual_engineering_updates']==42 and g['scientific_updates']==0
helper=BASE/'stage_runtime_v1/zero_update_GPU_entry.py';assert sha(helper)=='9b37217ea0616e9d97bdad3fe09cf67f4c35ec86798f39f71f67fbcc160510d3'
prior=read(BASE/'root_warm_admission_v1/CUDA_source_release_v2/admissions/repeat_f0_inner__marginal_tether.json','2c46a6ab682b3aa22df791493fadf98a229c989e6d8773223a7bfbb348e55635')
key='repeat_f0_inner__marginal_ssl_frozen';remote_out=ROOT+'/zero_worker_GPU_entry_v2'
authority=put('SOURCE_AUTHORITY.json',{'schema':'root_zero_GPU_worker_source_authority_v1','passed':True,'mode':'cuda_engineering','max_updates':2,'research_updates':0,
    'source_hashes':facts['source_hashes'],'actual_optimizer_budget':0,'actual_backward_budget':0,'meaning':'Constructor schema capacity2 is unused. Root-authorized helper forbids every operation. No worker.run.'})
root={'schema':'supervised_adaptation_root_admission_v1','status':'ADMITTED','proposal_sha256':facts['proposal_sha256'],'core_source_sha256':facts['core_source_sha256'],
    'kind':'cuda_engineering','target_updates':2,'scopes':['repeat_f0_inner'],'arms':['marginal_tether'],'permitted_devices':['cuda:0'],
    'bound_refs':{k:r['sha256'] for k,r in prior['refs'].items() if k not in ('root_admission','CUDA_gate')},
    'actual_optimizer_updates_admitted':0,'actual_backward_calls_admitted':0,'scientific_updates_admitted':0,
    'core_views_reused_only_for_zero_update_construction':True,'independent_zero_helper_required':True}
rootref=put('CORE_ZERO_CONSTRUCTION_ADMISSION.json',root)
engine=dict(prior);engine['refs']=dict(prior['refs'],root_admission={'path':remote_out+'/CORE_ZERO_CONSTRUCTION_ADMISSION.json','sha256':rootref['sha256']})
i={'schema':'warm_adaptation_engineering_request_v1','mode':'cuda_engineering','research_updates_admitted':0,
    'source_hashes':facts['source_hashes'],'engineering_authority':{'path':remote_out+'/SOURCE_AUTHORITY.json','sha256':authority['sha256']},
    'simulation_only':False,'chain_id':'repeat_f0_inner__marginal_tether','scope':'repeat_f0_inner','arm':'marginal_tether','stage':'supervised_adaptation',
    'seed':c['seeds']['repeat_f0_inner'],'study_binding':dict(facts['study_binding'],freeze_sha256=None),'scope_binding':c['scopes']['repeat_f0_inner'],
    'parent_binding':c['parents'][key],'initial_state_binding':c['initial_states'][key],
    'stage_capsule':c['stage_capsules'][key],'audit_capsule':c['audit_capsules'][key],'environment_contract':c['environment_contract'],
    'threads':2,'start_step':0,'target_step':2,'checkpoint_points':[0,2],'output_dir':remote_out+'/main','engine_admission':engine}
request=put('REQUEST.json',{'schema':'warm_zero_GPU_entry_request_v1','engineering_request':i,'main_output_directory':remote_out+'/main','fresh_output_directory':remote_out+'/fresh'})
auth=put('AUTHORIZATION.json',{'schema':'warm_zero_update_GPU_entry_authorization_v1','status':'ADMITTED','request_sha256':request['sha256'],
    'helper_sha256':sha(helper),'proposal_sha256':facts['proposal_sha256'],'core_source_sha256':facts['core_source_sha256'],'source_hashes':facts['source_hashes'],
    'worker_source_bundle_sha256':facts['study_binding']['source_bundle_sha256'],'permitted_modes':['main','fresh'],'scope':'repeat_f0_inner','arm':'marginal_tether',
    'output_directory':remote_out,'optimizer_updates':0,'backward_calls':0,'scientific_updates':0,'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
rp=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003\remote.py');assert sha(rp)=='65031b1cdadfdf43fbee092c83b20cbef3579c490bbe9ff6f37b9b4562804bf2'
spec=importlib.util.spec_from_file_location('root_zero_remote',rp);remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
def call(command,script=None):
    with contextlib.redirect_stdout(io.StringIO()):raw=remote.run(command,script=script,timeout=60)
    return json.loads(raw.decode('utf-8'))
call(shlex.join([PY,'-X','utf8','-B','-']),"import json\nfrom pathlib import Path\np=Path("+repr(remote_out)+")\nassert not p.exists()\np.mkdir(parents=True,exist_ok=False)\nprint(json.dumps({'new_root':str(p)}))\n")
files={remote_out+'/zero_update_GPU_entry.py':helper}
for ref in (authority,rootref,request,auth):files[remote_out+'/'+Path(ref['path']).name]=Path(ref['path'])
for destination,local in files.items():
    with contextlib.redirect_stdout(io.StringIO()):remote.upload(local,destination)
call(shlex.join([PY,'-X','utf8','-B','-']),"import json,hashlib\nfrom pathlib import Path\nrows="+repr({d:sha(p) for d,p in files.items()})+"\nfor p,h in rows.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h\nprint(json.dumps({'all_source_and_authority_bytes_exact':True}))\n")
common=[PY,'-X','utf8','-B',remote_out+'/zero_update_GPU_entry.py','--request',remote_out+'/REQUEST.json','--request-sha256',request['sha256'],
    '--authorization',remote_out+'/AUTHORIZATION.json','--authorization-sha256',auth['sha256']]
main=call('CUBLAS_WORKSPACE_CONFIG=:4096:8 '+shlex.join(common+['--phase','main']))
put('ACTUAL_MAIN_REFERENCE.json',main)
fresh=call('CUBLAS_WORKSPACE_CONFIG=:4096:8 '+shlex.join(common+['--phase','fresh','--main-result',main['path'],'--main-result-sha256',main['sha256']]))
put('ACTUAL_FRESH_REFERENCE.json',fresh)
payload=call(shlex.join([PY,'-X','utf8','-B','-']),"import json,hashlib\nfrom pathlib import Path\nrefs="+repr({'main':main,'fresh':fresh})+"\nout={}\nfor k,r in refs.items():\n p=Path(r['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'];out[k]=json.loads(p.read_text('utf8'))\nprint(json.dumps(out))\n")
assert payload['main']['passed'] and payload['fresh']['passed'] and payload['fresh']['same_GPU_parent_query_prediction_exact'] and payload['fresh']['full_saved_state_and_FIT_decode_exact']
for v in payload.values():assert v['optimizer_updates']==v['backward_calls']==v['scientific_updates']==v['actual_completed_steps']==0
gate={'schema':'root_whole_worker_representative_zero_GPU_entry_gate_v1','passed':True,'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'source_hashes':facts['source_hashes'],'worker_source_bundle_sha256':facts['study_binding']['source_bundle_sha256'],
    'proposal_sha256':facts['proposal_sha256'],'core_source_sha256':facts['core_source_sha256'],'actual':payload,
    'main_reference':main,'fresh_reference':fresh,'helper_sha256':sha(helper),'checked_chains':1,'checked_saved_points':1,
    'actual_optimizer_updates':0,'actual_backward_calls':0,'scientific_updates':0,'query_truth_reads':0,
    'engineering_core42_repeated':False,'representative_entry_and_FIT_query_decode_proof_not_twelve_pipeline_or_trajectory_proof':True}
print(json.dumps(put('ROOT_ZERO_GPU_ENTRY_GATE.json',gate),ensure_ascii=False))
