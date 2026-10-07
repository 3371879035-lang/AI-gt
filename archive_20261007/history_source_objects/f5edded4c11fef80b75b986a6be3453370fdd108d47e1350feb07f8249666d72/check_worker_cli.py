"""CPU-only, explicit synthetic CLI fixtures; 14 planned real optimizer calls.

Two SSL2 stages, four head2 stages, and two scratch terminal2->3 continuations.
Each result is audited by a separate process covering every saved point.
No actual FIT packet, research endpoint, SSH or CUDA context is used here.
"""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
import research_worker as worker
import packet_contract as pc

HERE=Path(__file__).resolve().parent
CONTROL=HERE.parent/'controller_v1/control_schema.py'
SCOPE='synthetic_engineering_only'

def save(path,value):torch.save(value,path);return worker.sha(path)
def packet(x,ids,kind):
    tensor_name={'features':'raw_fit_x22','targets':'fit_y_physical','query':'raw_query_x22'}[kind]
    value={'schema':{'features':'feature_SSL_raw_FIT_packet_v1','targets':'feature_head_FIT_target_packet_v1','query':'feature_saved_query_features_v1'}[kind],
        'scope':SCOPE,'query_ids' if kind=='query' else 'fit_ids':ids,tensor_name:x,
        'ordered_ids_sha256':worker.ids_sha(ids),'tensor_sha256':pc.tensor_sha(x),
        'provenance':{'synthetic_engineering_only':True,'query_targets_parsed':False,'original689_features_or_targets_parsed':False}}
    if kind=='targets':value['target_names']=['tap_iron','tap_time_len']
    else:value.update(feature_names=pc.FIELDS,coordinate_contract=pc.COORDINATES)
    return value

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    require=worker.require
    require(Path(sys.executable).resolve()==Path('D:/python/python.exe').resolve() and sys.flags.utf8_mode and sys.flags.dont_write_bytecode,'Authorized Dpython UTF8/-B')
    require(not torch.cuda.is_initialized(),'No CUDA context')
    output=Path(args.output);require(output.is_absolute() and not output.exists(),'One preserved engineering attempt');output.mkdir()
    sources={name:worker.sha(CONTROL if name=='control_schema.py' else HERE/name) for name in worker.SOURCE_FILES}
    for name in worker.SOURCE_FILES:ast.parse((CONTROL if name=='control_schema.py' else HERE/name).read_text(encoding='utf-8'))
    rng=torch.Generator(device='cpu').manual_seed(712003)
    x=torch.randn((12,22),generator=rng,dtype=torch.float64);x[:,21]=torch.arange(12)%2
    q=torch.randn((5,22),generator=rng,dtype=torch.float64);q[:,21]=torch.arange(5)%2
    y=torch.column_stack((500+10*x[:,0],100+2*x[:,1]))
    fit_ids=['SYNTHETIC_FIT_'+str(i) for i in range(12)];query_ids=['SYNTHETIC_QUERY_'+str(i) for i in range(5)]
    values={'features':packet(x,fit_ids,'features'),'targets':packet(y,fit_ids,'targets'),'query':packet(q,query_ids,'query')}
    capsules={};hashes={}
    for stage in ('ssl','head'):
        capsule=output/(stage+'_capsule');capsule.mkdir()
        for name in worker.SOURCE_FILES:shutil.copyfile(CONTROL if name=='control_schema.py' else HERE/name,capsule/name)
        kinds=['features'] if stage=='ssl' else ['features','targets','query'];refs={}
        for kind in kinds:
            name=worker.PACKET_FILES[kind];digest=save(capsule/name,values[kind]);hashes[kind]=digest
            refs[kind]={'file':name,'sha256':digest,'ordered_ids_sha256':values[kind]['ordered_ids_sha256']}
        manifest={'schema':'feature_stage_capsule_v1','stage':stage,'scope':SCOPE,'simulation_only':True,'source_hashes':sources,'packets':refs}
        worker.write_new(capsule/'CAPSULE.json',manifest)
        capsules[stage]={'path':str(capsule),'manifest_sha256':worker.sha(capsule/'CAPSULE.json')}
    # torch serialization should be byteexact for one saved input across stages.
    require(worker.sha(output/'ssl_capsule/features.pt')==worker.sha(output/'head_capsule/features.pt'),'Exact common FIT feature packet')
    env={'schema':'feature_stage_environment_v1','runtime':{'python':platform.python_version(),'torch':torch.__version__,
        'numpy':np.__version__,'torch_cuda_runtime':torch.version.cuda,'platform':sys.platform,'threads':2,'interop_threads':1,'deterministic_algorithms':True}}
    worker.write_new(output/'ENVIRONMENT.json',env)
    scope_binding={'FIT_features_sha256':hashes['features'],'FIT_targets_sha256':hashes['targets'],'query_features_sha256':hashes['query'],
        'ordered_FIT_ids_sha256':worker.ids_sha(fit_ids),'ordered_query_ids_sha256':worker.ids_sha(query_ids)}
    four={'proposal_sha256':worker.sha(HERE.parent/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json'),
        'raw_coordinate_amendment_sha256':worker.sha(HERE/'RAW_COORDINATE_AMENDMENT.json'),
        'source_bundle_sha256':worker.digest(sources),'environment_sha256':worker.sha(output/'ENVIRONMENT.json')}
    freeze={'schema':'feature_stage_source_freeze_v1','status':'valid','simulation_only':True,'study_binding':four,'source_hashes':sources,
        'scopes':{SCOPE:scope_binding},'seeds':{SCOPE:263003},'stage_capsules':{SCOPE:capsules},'threads_per_worker':2,
        'environment_contract':{'path':str(output/'ENVIRONMENT.json'),'sha256':worker.sha(output/'ENVIRONMENT.json')},
        'engineering_SSL_target':2,'engineering_head_targets':[2,3],'engineering_head_ceiling':3,'engineering_checkpoint_points':[0,1,2,3]}
    freeze_path=output/'FREEZE.json';worker.write_new(freeze_path,freeze);freeze_sha=worker.sha(freeze_path)
    study=dict(four,freeze_sha256=freeze_sha);runs=[];updates=0;backward=0;ordinal=0
    def run(stage,arm,target=2,parent=None,boundary=None,suffix=''):
        nonlocal updates,backward,ordinal
        ordinal+=1;folder=output/(arm+'_'+stage+suffix);intent_path=output/('intent_'+str(ordinal)+'.json')
        intent={'schema':'feature_stage_launch_intent_v1','simulation_only':True,'launch_authorized':False,'ordinal':ordinal,
            'chain_id':SCOPE+'__'+arm,'scope':SCOPE,'arm':arm,'stage':stage,'seed':263003,
            'start_step':2 if parent else 0,'target_step':target,'study_binding':study,
            'scope_binding':{k:scope_binding[k] for k in (worker.FIT_KEYS if stage=='ssl' else worker.HEAD_KEYS)},
            'parent_checkpoint_sha256':parent['sha256'] if parent else None,'ssl_boundary_checkpoint_sha256':boundary['sha256'] if boundary else None,
            'threads_per_worker':2,'primary_gate_required_for_deeper':False,'target_is_administrative_not_learned_stop':True,
            'capsule':capsules[stage],'environment_contract':freeze['environment_contract'],
            'parent_checkpoint':{k:parent[k] for k in ('path','sha256')} if parent else None,
            'ssl_boundary_checkpoint':{k:boundary[k] for k in ('path','sha256')} if boundary else None,'output_dir':str(folder)}
        worker.write_new(intent_path,intent)
        argv=[sys.executable,'-X','utf8','-B',str(Path(capsules[stage]['path'])/'research_worker.py'),
            '--intent',str(intent_path),'--intent-sha',worker.sha(intent_path),'--freeze',str(freeze_path),'--freeze-sha',freeze_sha,'--device','cpu']
        completed=subprocess.run(argv,stdin=subprocess.DEVNULL,capture_output=True,encoding='utf-8',timeout=45,shell=False)
        if completed.returncode:
            failure=folder/'FAILED.json'
            if failure.exists():
                f=worker.read(failure);updates+=f['optimizer_steps'];backward+=f['backward_calls']
            raise RuntimeError(completed.stderr[-6000:])
        result_path=folder/'RESULT.json';result=worker.read(result_path);updates+=result['optimizer_steps'];backward+=result['backward_calls']
        request={'schema':'feature_stage_saved_audit_request_v1','intent':{'path':str(intent_path),'sha256':worker.sha(intent_path)},
            'worker_receipt':{'path':str(result_path),'sha256':worker.sha(result_path)},'output':str(output/('audit_'+str(ordinal)+'.json'))}
        req_path=output/('request_'+str(ordinal)+'.json');worker.write_new(req_path,request)
        audit_argv=[sys.executable,'-X','utf8','-B',str(Path(capsules[stage]['path'])/'saved_audit.py'),
            '--request',str(req_path),'--request-sha',worker.sha(req_path),'--freeze',str(freeze_path),'--freeze-sha',freeze_sha,'--device','cpu']
        audit=subprocess.run(audit_argv,stdin=subprocess.DEVNULL,capture_output=True,encoding='utf-8',timeout=45,shell=False)
        require(audit.returncode==0,'Freshsaved CLI failed: '+audit.stderr[-6000:])
        a=worker.read(request['output']);require(a['passed'] and a['optimizer_updates']==a['backward_calls']==0,'Saved audit zero update')
        require(a['identity']['pid']!=result['identity']['pid'],'Actual fresh process audit')
        runs.append({'stage':stage,'arm':arm,'start':intent['start_step'],'target':target,'result':worker.ref(result_path),
            'audit':worker.ref(request['output']),'updates':result['optimizer_steps'],'backward':result['backward_calls'],'checked_points':a['checked_saved_point_count']})
        print(json.dumps({'run':ordinal,'stage':stage,'arm':arm,'updates':result['optimizer_steps'],'all_saved_points':a['checked_saved_point_count'],'CPU_only':True}),flush=True)
        return result
    try:
        learned={arm:run('ssl',arm) for arm in worker.ARMS[2:]}
        heads={arm:run('head',arm,boundary=learned[arm]['terminal_checkpoint'] if arm in learned else None) for arm in worker.ARMS}
        first=run('head','scratch_mae',target=3,parent=heads['scratch_mae']['terminal_checkpoint'],suffix='_resume_A')
        second=run('head','scratch_mae',target=3,parent=heads['scratch_mae']['terminal_checkpoint'],suffix='_resume_B')
        a=torch.load(first['terminal_checkpoint']['path'],map_location='cpu',weights_only=False)
        b=torch.load(second['terminal_checkpoint']['path'],map_location='cpu',weights_only=False)
        sys.path.insert(0,str(HERE));import stage_engine
        require(stage_engine.tree_hash(a['session'])==stage_engine.tree_hash(b['session']) and stage_engine.tree_hash(a['runtime_state'])==stage_engine.tree_hash(b['runtime_state']),'Independent same-terminal next update fullstate exact')
        require(updates==backward==14 and not torch.cuda.is_initialized(),'Exact engineering counts; no CUDA context')
        worker.write_new(output/'CPU_WORKER_CLI_GATE.json',{'schema':'feature_stage_CPU_worker_CLI_gate_v1','passed':True,'source_hashes':sources,
            'actual_optimizer_updates':updates,'actual_backward_calls':backward,'actual_research_updates':0,'actual_FIT_data_read':False,
            'query_truth_read':False,'GPU_context_initialized':False,'synthetic_scope':SCOPE,'scientific_SSL6000_completed':False,
            'fresh_saved_process_audits':8,'all_segment_saved_points_checked':True,'same_terminal_next_update_state_exact':True,
            'runs':runs,'checker_source_sha256':worker.sha(__file__)})
        print(json.dumps({'gate':str(output/'CPU_WORKER_CLI_GATE.json'),'sha256':worker.sha(output/'CPU_WORKER_CLI_GATE.json'),'actual_updates':updates,'actual_backward':backward,'research_updates':0}))
    except BaseException as error:
        worker.write_new(output/'CPU_WORKER_CLI_FAILED.json',{'schema':'feature_stage_CPU_worker_CLI_failure_v1','passed':False,
            'error':str(error),'actual_optimizer_updates_before_failure':updates,'actual_backward_calls_before_failure':backward,
            'source_hashes':sources,'completed_runs':runs,'automatic_retry':False})
        raise

if __name__=='__main__':main()
