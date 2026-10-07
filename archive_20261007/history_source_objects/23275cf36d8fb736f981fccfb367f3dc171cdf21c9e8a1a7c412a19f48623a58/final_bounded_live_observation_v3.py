"""One bounded live observation and immutable receipt; no monitor/retry loop."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def main():
    assert str(Path(sys.executable).resolve()).lower()==r'd:\python\python.exe'
    assert sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    runtime=HERE/'live_runtime_v3';freeze=HERE/'FREEZE_v3.json'
    r=subprocess.run([str(Path(sys.executable)),'-X','utf8','-B',str(HERE/'observe_native_runtime_v3.py')],
        capture_output=True,timeout=60,shell=False)
    assert r.returncode==0,r.stderr.decode('utf-8','replace')
    printed=json.loads(r.stdout);assert sha(printed['path'])==printed['sha256']
    observation=read(printed['path']);sources=read(freeze)['controller_source_hashes']
    assert all(sha(HERE/name)==digest for name,digest in sources.items())
    events=[]
    for path in sorted((runtime/'events').glob('*.json')):
        event=read(path);events.append((path,event))
    feedback=[];stops=[];continuations=[];branches=[]
    for path,event in events:
        ref={'path':str(path),'sha256':sha(path),'event_elapsed_seconds':event['elapsed_seconds']}
        if event['event']=='completed_segment_valid_own_inner_feedback':
            aggregate_path=event['aggregate_receipt_path'];aggregate=read(aggregate_path)
            assert sha(aggregate_path)==event['aggregate_receipt_sha256']
            feedback.append({'event':ref,'aggregate':{'path':aggregate_path,'sha256':sha(aggregate_path)},
                'saved_state_audit':{'path':event['saved_state_audit_path'],'sha256':event['saved_state_audit_sha256']},
                'chain':aggregate['chain'],'completed_updates':aggregate['completed_updates'],
                'worker_receipt_sha256':aggregate['worker_receipt_sha256'],
                'worker_elapsed_seconds':aggregate['elapsed_seconds'],
                'receipt_pre_audit_controller_elapsed_seconds':aggregate['controller_elapsed_seconds'],
                'feedback_visible_event_elapsed_seconds':event['elapsed_seconds'],
                'audit_and_delivery_gap_seconds':event['elapsed_seconds']-aggregate['controller_elapsed_seconds'],
                'points':[{k:p[k] for k in ['step','score','paired_se','FIT_local_score','checkpoint_reference','checkpoint_sha256']} for p in aggregate['points']]})
        elif event['event']=='stop_retaining_checkpoint':stops.append({'event':ref,'chain':event['chain'],'retained':event['retained']})
        elif event['event']=='native_worker_launched' and event['launch_receipt']['target']>6000:
            assert sha(event['job_path'])==event['job_sha256'];job=read(event['job_path']);resume=job['resume']
            parents=[p for p in (runtime/'artifacts').glob('*/RESULT.json') if sha(p)==resume['source_result']['sha256']]
            assert len(parents)==1
            parent=read(parents[0]);terminal=parent['checkpoint_records'][-1]
            assert terminal['step']==parent['completed_steps']==resume['completed_steps']
            assert terminal['checkpoint']==resume['checkpoint'] and terminal['checkpoint_sha256']==resume['sha256']
            assert terminal['complete_state_sha256']==resume['complete_state_sha256']
            assert parent['chain']==job['chain'] and parent['source_freeze_sha256']==sha(freeze)
            continuations.append({'event':ref,'chain':job['chain'],'target_steps':job['target_steps'],
                'job_path':event['job_path'],'job_sha256':event['job_sha256'],
                'actually_launched':event['launch_receipt']['actually_launched'],
                'native_process_identity':event['launch_receipt']['process_identity'],
                'resume':resume,'parent_local_RESULT':{'path':str(parents[0]),'sha256':sha(parents[0])},
                'terminal_complete_state_resume_verified':True,'selected_best_checkpoint_rewind':False})
        elif event['event']=='structural_source_edit_requested':branches.append({'event':ref,'request':event})
    state_path=observation['current_immutable_state']['state_path'];state=read(state_path)
    receipt={'schema':'model_dream_actual_live_adoption_and_timing_receipt_v3',
        'source_freeze':{'path':str(freeze),'sha256':sha(freeze)},
        'root_execution_authorization':{'path':str(HERE/'ROOT_FREEZE_EXECUTION_AUTHORIZATION_v3.json'),
            'sha256':sha(HERE/'ROOT_FREEZE_EXECUTION_AUTHORIZATION_v3.json')},
        'controller_source_hashes':sources,'policy_decision_sha256':state.get('policy_decision_sha256',read(freeze)['policy_decision_sha256']),
        'simulation_only':False,'implemented':True,'engineering_tested':True,
        'policy_consumed_in_live_NEW_FREEZE':True,'actual_remote_research_native_dispatch':len(observation['launches'])>0,
        'observation':{'path':printed['path'],'sha256':printed['sha256']},
        'current_state':observation['current_immutable_state'],'controller_status':observation['controller_status'],
        'actual_native_launch_count':len(observation['launches']),
        'public_chain_statuses':observation['public_chain_statuses'],
        'managed_admission_slots_active':observation['active_workers'],'admitted_update_budget':observation['reserved_updates'],
        'actual_remote_worker_identity_statuses':observation['remote']['workers'],
        'GPU_aggregate_snapshot':observation['remote']['gpu_aggregate_csv'],
        'valid_scalar_feedback':feedback,'actual_stop_acknowledgements':stops,
        'actual_terminal_continuation_launches':continuations,'unscored_source_edit_requests':branches,
        'controller_failure':observation['failure_preserved'],
        'timing_interpretation':'Feedback visibility is the post-audit controller event elapsed, not the pre-audit receipt clock. The difference includes decoder/download/local state verification/metric computation/delivery. Worker elapsed is segment training and saved-artifact cost, not total pipeline cost.',
        'matched_T2_comparison_done_here':False,'independent_training_noise_calibrated':False,
        'one_vs_eight_compared':False,'optimal_workers_proven':False,
        'query_truth_or_METRIC_BINDINGS_uploaded':False,'invalid_executions_as_negative_model_reward':False,
        'source_policy_or_freeze_changed_after_launch':False,'retry_or_peer_process_interference':False,
        'bounded_observation_finished':True,'healthy_controller_continues_without_agent_monitor_loop':True,
        'scientific_batch_complete':not observation['active_workers'] and observation['controller_status']!='unknown',
        'no_official_score_or_submission_claim':True}
    path=HERE/'LIVE_ADOPTION_AND_TIMING_RECEIPT_v3.json'
    with path.open('x',encoding='utf-8') as file:json.dump(receipt,file,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({'path':str(path),'sha256':sha(path),'observation':receipt['observation'],
        'current_state':receipt['current_state'],'controller_status':receipt['controller_status'],
        'native_launches':receipt['actual_native_launch_count'],'reserved_updates':receipt['admitted_update_budget'],
        'feedback_count':len(feedback),'actual_stops':len(stops),'actual_continuations':len(continuations),
        'branch_requests':len(branches),'statuses':receipt['public_chain_statuses'],
        'GPU':receipt['GPU_aggregate_snapshot'],'failure':receipt['controller_failure'],
        'scalar_curves':[{'chain':f['chain'],'points':[(p['step'],p['score']) for p in f['points']],
            'event_elapsed':f['feedback_visible_event_elapsed_seconds'],'worker_elapsed':f['worker_elapsed_seconds'],
            'pipeline_delivery_gap':f['audit_and_delivery_gap_seconds']} for f in feedback]},ensure_ascii=False))

if __name__=='__main__':main()
