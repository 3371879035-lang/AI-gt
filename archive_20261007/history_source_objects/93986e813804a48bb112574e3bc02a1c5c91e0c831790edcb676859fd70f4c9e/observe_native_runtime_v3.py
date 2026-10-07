"""Read-only own-controller/own-worker and aggregate GPU resource observations."""
import datetime as dt
import hashlib
import json
import subprocess
import sys
import uuid
from pathlib import Path
import psutil
from native_transport import NativeTransport,sha

HERE=Path(__file__).resolve().parent
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def main():
    assert str(Path(sys.executable).resolve()).lower()==r'd:\python\python.exe'
    assert sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    freeze_path=HERE/'FREEZE_v3.json';freeze=read(freeze_path);freeze_sha=sha(freeze_path)
    assert freeze_sha=='afb1bdcf735cf347b28c02557304f01ce981cd1d87bbf6bf7269024475d3e729'
    runtime=HERE/'live_runtime_v3'
    pointer=read(runtime/'CURRENT_STATE.json');assert sha(pointer['state_path'])==pointer['state_sha256']
    state=read(pointer['state_path']);assert state['source_freeze_sha256']==freeze_sha
    authority=read(runtime/'CONTROLLER_CURRENT_AUTHORITY.json')
    assert sha(authority['identity_receipt_path'])==authority['identity_receipt_sha256']
    ident=authority['process_identity']
    try:
        process=psutil.Process(ident['pid'])
        controller_status='alive_exact' if process.create_time()==ident['created'] and process.exe()==ident['exe'] and process.cmdline()==ident['cmdline'] else 'recorded_identity_ended'
    except psutil.NoSuchProcess:controller_status='confirmed_absent'
    except psutil.Error:controller_status='unknown'
    launches=[]
    for path in sorted((runtime/'events').glob('*__native_worker_launched.json')):
        event=read(path);launches.append({'event_path':str(path),'event_sha256':sha(path),'chain':event['chain'],
            'launch_receipt':event['launch_receipt'],'job_sha256':event['job_sha256']})
    payload=[]
    for event in launches:
        receipt=event['launch_receipt'];assert receipt['source_freeze_sha256']==freeze_sha
        payload.append({'chain':event['chain'],'target_steps':receipt['target'],'output':receipt['remote_output'],
            'identity':receipt['process_identity'],'launch_directory':receipt['remote_launch_directory']})
    transport=NativeTransport(freeze,freeze_sha)
    for item in payload:
        transport._within(item['output']);transport._within(item['launch_directory'])
    remote=transport._python('''import datetime as dt,hashlib,json,subprocess,psutil
from pathlib import Path
payload='''+repr(payload)+'''
workers=[]
for item in payload:
    ident=item['identity'];value=dict(chain=item['chain'],target_steps=item['target_steps'],output=item['output'],recorded_pid=ident['pid'])
    try:
        p=psutil.Process(ident['pid'])
        exact=p.create_time()==ident['created'] and p.exe()==ident['exe'] and p.cmdline()==ident['cmdline']
        value['identity_status']='alive_exact' if exact else 'recorded_identity_ended'
        if exact:value.update(own_worker_cpu_user_seconds=p.cpu_times().user,own_worker_cpu_system_seconds=p.cpu_times().system,own_worker_rss_bytes=p.memory_info().rss,own_worker_OS_threads=p.num_threads())
    except psutil.NoSuchProcess:value['identity_status']='confirmed_absent'
    except psutil.Error:value['identity_status']='unknown'
    out=Path(item['output']);launch=Path(item['launch_directory'])
    value['CHILD_CREATED_present']=(launch/'CHILD_CREATED.json').exists()
    value['DRIVER_present']=(launch/'DRIVER.json').exists()
    value['saved_checkpoint_filename_steps']=[int(p.stem.split('_')[-1]) for p in sorted(out.glob('step_*.pt'))]
    value['saved_filename_steps_are_not_a_complete_result_counter_audit']=True
    for kind in ['RESULT','FAILED']:
        path=out/(kind+'.json')
        if path.exists():
            raw=path.read_bytes();record=json.loads(raw)
            value[kind+'_sha256']=hashlib.sha256(raw).hexdigest()
            value[kind+'_status']=record.get('status',record.get('schema'))
            value[kind+'_declared_AdamW_updates']=record.get('AdamW_steps_this_process',record.get('actual_AdamW_updates'))
    workers.append(value)
gpu=subprocess.run(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,shell=False)
print(json.dumps(dict(observed_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),workers=workers,gpu_aggregate_csv=gpu.stdout.strip(),gpu_observer_exit_code=gpu.returncode,gpu_utilization_is_single_snapshot=True,other_process_identities_read=False,source_or_training_state_modified=False)))
''')
    feedback=[];previous_steps={}
    for ref in state['completed_feedback_receipts']:
        assert sha(ref['path'])==ref['sha256']
        receipt=read(ref['path'])
        start=previous_steps.get(receipt['chain'],0)
        assert receipt['completed_updates']>start
        delta=receipt['completed_updates']-start;previous_steps[receipt['chain']]=receipt['completed_updates']
        feedback.append({'path':ref['path'],'sha256':ref['sha256'],'chain':receipt['chain'],
            'segment_updates':delta,
            'completed_updates':receipt['completed_updates'],'elapsed_seconds':receipt['elapsed_seconds'],
            'points':[{'step':p['step'],'score':p['score'],'paired_se':p['paired_se']} for p in receipt['points']]})
    result={'schema':'model_dream_actual_native_runtime_observation_v3','source_freeze_sha256':freeze_sha,
        'policy_decision_sha256':freeze['policy_decision_sha256'],'simulation_only':False,
        'controller_authority_sha256':sha(runtime/'CONTROLLER_CURRENT_AUTHORITY.json'),
        'controller_status':controller_status,'current_immutable_state':pointer,
        'public_chain_statuses':{c['name']:c['status'] for c in state['chains']},
        'active_workers':state['active_workers'],'reserved_updates':state['reserved_updates'],
        'native_launch_event_count':len(launches),'launches':launches,'remote':remote,
        'valid_complete_feedback_count':len(feedback),'valid_scalar_feedback':feedback,
        'actual_updates_from_complete_checked_segments':sum(r['segment_updates'] for r in feedback),
        'update_sum_note':'Only valid completed segments; each chain cumulative step is differenced before summing; ongoing or invalid execution updates are excluded here',
        'one_vs_eight_compared':False,'optimal_workers_proven':False,'query_truth_or_METRIC_BINDINGS_uploaded':False,
        'failure_preserved':read(runtime/'CONTROLLER_FAILED_PRESERVED.json') if (runtime/'CONTROLLER_FAILED_PRESERVED.json').exists() else None}
    observations=runtime/'resource_observations';observations.mkdir(exist_ok=True)
    path=observations/(dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex+'.json')
    with path.open('x',encoding='utf-8') as file:json.dump(result,file,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({'path':str(path),'sha256':sha(path),'controller_status':controller_status,
        'native_launch_event_count':len(launches),'active_workers':state['active_workers'],
        'reserved_updates':state['reserved_updates'],'public_chain_statuses':result['public_chain_statuses'],
        'valid_complete_feedback_count':len(feedback),'gpu_aggregate':remote['gpu_aggregate_csv'],
        'actual_remote_workers_alive_exact':sum(w['identity_status']=='alive_exact' for w in remote['workers']),
        'remote_RESULT_count_awaiting_or_after_audit':sum('RESULT_sha256' in w for w in remote['workers']),
        'worker_saved_steps':{w['chain']+'__to'+str(w['target_steps']):w['saved_checkpoint_filename_steps'] for w in remote['workers']},
        'controller_failed':result['failure_preserved'] is not None},ensure_ascii=False))

if __name__=='__main__':main()
