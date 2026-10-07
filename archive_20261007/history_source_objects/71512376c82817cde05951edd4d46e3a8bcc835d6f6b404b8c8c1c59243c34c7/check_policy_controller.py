"""Engineering checks: mock transport, aggregate-only feedback, zero GPU work.

Also exercises the real native argv launch source with a zero-training child and
the real worker's output-directory validation. Recovery uses an actually ended
local child controller and immutable state paths, never a fabricated live claim.
"""
import argparse
import base64
import copy
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path
import numpy as np
from policy_controller import HERE, PolicyController, read, POLICY_HOME
from native_transport import canonical_hash, sha, worker_launch_source
from local_scalar_scorer import LocalScalarScorer
sys.path.insert(0, str(POLICY_HOME))
from dispatch_adapter import prepare_future_freeze, write_new, next_actions
from policy_api import SUPPORTED_PROTOCOLS


class MockTransport:
    simulation_only = True
    def __init__(self, freeze, freeze_sha):
        self.freeze, self.freeze_sha = freeze, freeze_sha
        self.launched = []
        self.polls = 0
    def launch(self, path, job, argv, argv_sha):
        assert canonical_hash(argv) == argv_sha and argv[1:4] == ['-X', 'utf8', '-B']
        assert set(job) == {'schema','chain','scope','method','seed','target_steps','capsule','output','device','threads','resume'}
        if job['resume']:
            assert job['resume']['completed_steps'] == (6000 if job['target_steps'] == 12000 else 12000)
            assert job['resume']['source_result']['sha256']
        self.launched.append(copy.deepcopy(job))
        return {'actually_launched': True, 'process_identity': {'kind': 'mock_only', 'number': len(self.launched)},
            'job_sha256': sha(path), 'source_freeze_sha256': self.freeze_sha,
            'remote_output': job['output'], 'simulation_only': True}
    def statuses(self, managed):
        self.polls += 1
        result = {}
        for child in managed:
            job = child['job']
            start = job['resume']['completed_steps'] if job['resume'] else 0
            steps = [s for s in self.freeze['protocol']['checkpoint_steps'] if start < s <= job['target_steps'] or (start == 0 and s == 0)]
            value = {'schema': 'model_dream_worker_result_v1', 'status': 'complete',
                'chain': job['chain'], 'scope': job['scope'], 'method': job['method'], 'seed': job['seed'],
                'initial_steps': start, 'completed_steps': job['target_steps'], 'segment_updates': job['target_steps']-start,
                'AdamW_steps_this_process': 0 if job['method']=='opaque_invalid' else job['target_steps']-start,
                'backward_calls_this_process': job['target_steps']-start,
                'source_hashes': {}, 'config': {}, 'packet_sha256': '1'*64, 'initial_parameter_sha256':'2'*64,
                'capsule_manifest_sha256':'3'*64,'source_freeze_sha256':self.freeze_sha,
                'elapsed_seconds':0.001,'query_truth_physically_absent':True,'query_metrics_computed':False,
                'checkpoint_records':[{'step':s,'checkpoint':job['output']+'/step'+str(s)+'.pt',
                    'checkpoint_sha256':'4'*64,'complete_state_sha256':'5'*64} for s in steps],
                'simulation_only':True,'not_a_real_model_training_result':True}
            raw=json.dumps(value,ensure_ascii=False).encode()
            import hashlib
            result[child['id']]={'result':value,'result_sha256':hashlib.sha256(raw).hexdigest(),
                'result_bytes_base64':base64.b64encode(raw).decode(),'result_path':job['output']+'/RESULT.json',
                'alive':True if self.polls==1 else (None if self.polls==2 else False)}
        return result


class AggregateMockScorer:
    simulation_only = True
    def __init__(self, freeze_sha): self.freeze_sha=freeze_sha;self.calls=[]
    def validate_anchor(self, binding, chain, scope):
        assert binding == {'simulation_only':True,'chain':chain,'scope':scope}
    def score(self,result_path,job,folder,start,elapsed,transport,anchor):
        result=read(result_path)
        assert result['AdamW_steps_this_process']==result['backward_calls_this_process']==result['segment_updates'], 'counterless invalid execution'
        self.calls.append(job['chain'])
        scores={0:82.,500:88.,2000:91.,6000:94.,12000:95.,20000:96.}
        if job['method']=='opaque_stop':scores={0:82.,500:95.,2000:94.,6000:93.,12000:92.,20000:91.}
        points=[{'step':r['step'],'score':scores[r['step']],'paired_se':.2,
            'checkpoint_reference':r['checkpoint'],'checkpoint_sha256':r['checkpoint_sha256'],
            'segment_terminal':r['step']==job['target_steps']} for r in result['checkpoint_records']]
        audit=folder/'MOCK_AUDIT.json';write_new(audit,{'passed':True,'simulation_only':True,'no_saved_decoder_or_training_claim':True})
        return {'aggregate':{'schema':'local_own_inner_feedback_receipt_v1','source_freeze_sha256':self.freeze_sha,
            'execution_valid':True,'own_inner_only':True,'chain':job['chain'],'scope':job['scope'],'points':points,
            'completed_updates':job['target_steps'],'elapsed_seconds':.001,'controller_elapsed_seconds':max(elapsed,.001),
            'worker_receipt_sha256':sha(result_path),'integration_fixture_only':True},
            'anchor_binding':{'simulation_only':True,'chain':job['chain'],'scope':job['scope']},
            'result':result,'saved_state_audit_path':str(audit),'saved_state_audit_sha256':sha(audit)}


def fixture(folder):
    initial,templates={},{}
    remote='/home/ubuntu/ai_gt_gpu_20261003/model_dream_cycle_v1'
    for fold in range(3):
        scope='repeat_f'+str(fold)+'_inner'
        for method in ['opaque_deepen','opaque_stop','opaque_invalid']:
            name=scope+'_'+method
            capsule=remote+'/capsules/'+scope
            job={'schema':'model_dream_worker_job_v1','chain':name,'scope':scope,'method':method,'seed':263103+fold,
                'target_steps':6000,'capsule':capsule,'output':remote+'/results/'+name+'__to06000',
                'device':'cuda:0','threads':2,'resume':None}
            path=folder/'jobs'/(name+'__to06000.json');write_new(path,job)
            argv=['/venv/bin/python','-X','utf8','-B',capsule+'/research_worker.py','--job',remote+'/jobs/'+path.name,
                '--freeze',remote+'/FREEZE.json','--freeze-sha','{freeze_sha256}']
            initial[name]={'job_path':str(path),'job_sha256':sha(path),'argv':argv,'argv_sha256':canonical_hash(argv)}
            templates[name]={}
            for target in [12000,20000]:
                static=copy.deepcopy(job);static.update(target_steps=target,output=remote+'/results/'+name+'__to'+str(target))
                args=['/venv/bin/python','-X','utf8','-B',capsule+'/research_worker.py','--job','{job}',
                    '--freeze','{freeze}','--freeze-sha','{freeze_sha256}']
                templates[name][str(target)]={'job':static,'template_sha256':canonical_hash(static),
                    'argv_template':args,'argv_template_sha256':canonical_hash(args),
                    'remote_job_path':remote+'/jobs/'+name+'__to'+str(target)+'.json'}
    manifest={'schema':'future_freeze_v1','source_freeze_is_new':True,'integration_fixture_only':True,
        'study_schema':'model_dream_source_freeze_v1','status':'valid','research_authorized':False,
        'protocol':SUPPORTED_PROTOCOLS[0],'max_workers':8,'threads_per_worker':2,'total_update_budget':180000,
        'initial_jobs':initial,'continuation_templates':templates,'transport':{'remote_freeze':remote+'/FREEZE.json'},
        'worker_source_hashes':{},'capsules':{s:{'packet_sha256':'1'*64,'manifest_sha256':'3'*64}
            for s in ['repeat_f0_inner','repeat_f1_inner','repeat_f2_inner']}}
    freeze=folder/'FUTURE_FREEZE_SIMULATION.json';prepare_future_freeze(manifest,freeze)
    return freeze


def ownership_check(folder):
    """Execute the exact native launch source and real worker.validate_job."""
    work=folder/'ownership';work.mkdir()
    stub=work/'ownership_worker.py'
    stub.write_text("import json,sys,time\nfrom pathlib import Path\nsys.path.insert(0,"+repr(str(HERE))+ ")\nfrom research_worker import validate_job\njob=json.loads(Path(sys.argv[1]).read_text()); freeze=json.loads(Path(sys.argv[2]).read_text()); m=json.loads(Path(sys.argv[3]).read_text())\nvalidate_job(job,Path(sys.argv[1]),freeze,m)\nout=Path(job['output']); assert not out.exists(); out.mkdir(parents=True,exist_ok=False)\n(out/'OWNERSHIP.json').write_text(json.dumps(dict(passed=True,worker_created_output=True,training_updates=0)))\ntime.sleep(.2)\n",encoding='utf-8')
    from source.packet_contract import METHODS
    method=METHODS[0];scope='repeat_f0_inner';name=scope+'_'+method
    job={'schema':'model_dream_worker_job_v1','chain':name,'scope':scope,'method':method,'seed':263103,
        'target_steps':6000,'capsule':str(work/'capsule'),'output':str(work/'worker_output'),
        'device':'cuda:0','threads':2,'resume':None}
    jp=work/'job.json';write_new(jp,job)
    fp=work/'freeze.json';write_new(fp,{'initial_jobs':{name:{'job_sha256':sha(jp)}}})
    mp=work/'manifest.json';write_new(mp,{'scope':scope,'plan':{'seed':263103}})
    payload={'argv':[str(Path(sys.executable)),'-X','utf8','-B',str(stub),str(jp),str(fp),str(mp)],
        'output':job['output'],'launch_dir':str(work/'launch_directory'),'job_path':str(jp),'job_sha256':sha(jp),
        'freeze_path':str(fp),'freeze_sha256':sha(fp),'threads':2}
    r=subprocess.run([str(Path(sys.executable)),'-X','utf8','-B','-'],input=worker_launch_source(payload).encode(),
        capture_output=True,timeout=60,shell=False)
    assert r.returncode==0,r.stderr.decode('utf-8','replace')
    receipt=json.loads(r.stdout)
    import psutil
    process=psutil.Process(receipt['process_identity']['pid'])
    try: process.wait(timeout=30)
    except psutil.NoSuchProcess: pass
    out=read(work/'worker_output/OWNERSHIP.json')
    assert out['passed'] and out['training_updates']==0
    assert (work/'launch_directory/DRIVER.json').exists() and not (work/'worker_output/DRIVER.json').exists()
    created=read(work/'launch_directory/CHILD_CREATED.json')
    assert created['pid']==receipt['process_identity']['pid'] and created['identity_handshake_pending'] is True
    return {'real_native_launch_source_executed':True,'real_worker_job_output_validator_executed':True,
        'worker_exclusive_output_creation':True,'launch_identity_outside_worker_output':True,
        'own_child_PID_preserved_before_identity_handshake':True,'training_updates':0}


def truth_gate_check(folder):
    """Exercise early/late audit and anchor drift gates without real truth."""
    path=folder/'truth_order_result.json'
    value={'schema':'model_dream_worker_result_v1','status':'complete','chain':'repeat_f0_inner_opaque',
        'scope':'repeat_f0_inner','method':'opaque','seed':1,'source_freeze_sha256':'1'*64,
        'source_hashes':{},'initial_steps':0,'completed_steps':6000,'segment_updates':6000,
        'AdamW_steps_this_process':6000,'backward_calls_this_process':6000,
        'query_truth_physically_absent':True,'query_metrics_computed':False,'packet_sha256':'2'*64,
        'capsule_manifest_sha256':'3'*64,'checkpoint_records':[{'step':s} for s in [0,500,2000,6000]]}
    write_new(path,value)
    scorer=LocalScalarScorer.__new__(LocalScalarScorer)
    scorer.freeze_sha='1'*64
    scorer.freeze={'worker_source_hashes':{},'protocol':SUPPORTED_PROTOCOLS[0],
        'capsules':{'repeat_f0_inner':{'packet_sha256':'2'*64,'manifest_sha256':'3'*64}}}
    calls=[]
    def forbidden_truth(scope):calls.append(scope);raise AssertionError('truth touched')
    scorer._truth=forbidden_truth
    class BadAudit:
        def audit_saved(self,*a,**k):raise RuntimeError('engineering audit failure')
    job={'chain':value['chain'],'scope':value['scope'],'method':'opaque','seed':1,'target_steps':6000,
         '_controller_source_result_path':'/study/RESULT.json'}
    try:
        scorer.score(path,job,folder,0,1,BadAudit(),None)
        raise AssertionError('failed audit scored')
    except RuntimeError as error:assert str(error)=='engineering audit failure'
    assert calls==[]
    import hashlib
    array_hash=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    scorer._prediction_hash=array_hash
    scorer._saved_state=lambda *a: {'engineering_stub_only':True}
    ids=np.array([10,11]);prediction=np.array([[2.,3.],[4.,5.]],dtype=np.float32)
    npz=folder/'truth_order_label_free.npz';np.savez(npz,query_ids=ids,prediction=prediction)
    fit=folder/'truth_order_FIT.json';write_new(fit,{'schema':'model_dream_FIT_diagnostic_v1',
        'FIT_training_diagnostic_not_independent_validation':True,'query_truth_accessed':False,
        'FIT_wmape_by_target':[.1,.2],'FIT_local_score':85.})
    checkpoint=folder/'truth_order_checkpoint_stub.pt';checkpoint.write_bytes(b'engineering-state-stub-not-trained')
    for record in value['checkpoint_records']:
        record.update(checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),complete_state_sha256='4'*64,
            prediction=str(npz),prediction_sha256=sha(npz),prediction_array_sha256=array_hash(prediction),
            FIT_evaluation=str(fit),FIT_evaluation_sha256=sha(fit))
    full=folder/'truth_order_full.json';write_new(full,value)
    class FixtureFiles:
        def __init__(self,fail_step):self.fail_step=fail_step;self.audited=[]
        def audit_saved(self,remote,result_sha,worker_job,record,artifact_dir):
            self.audited.append(record['step'])
            if record['step']==self.fail_step:raise RuntimeError('engineering late audit failure')
            return {'engineering_stub_only':True}
        def fetch(self,remote,local,expected):
            assert sha(remote)==expected
            return Path(remote)
    late=FixtureFiles(6000)
    try:
        scorer.score(full,job,folder,0,1,late,None)
        raise AssertionError('late failed audit scored')
    except RuntimeError as error:assert str(error)=='engineering late audit failure'
    assert late.audited==[0,500,2000,6000] and calls==[]
    anchor={'schema':'model_dream_verified_step0_anchor_v1','path':str(npz),
        'prediction_sha256':sha(npz),'prediction_array_sha256':array_hash(prediction),
        'query_ids_sha256':hashlib.sha256(json.dumps(ids.tolist(),ensure_ascii=False,allow_nan=False).encode()).hexdigest(),
        'chain':job['chain'],'scope':job['scope'],'source_freeze_sha256':'1'*64,
        'source_result_sha256':sha(full),'checkpoint_sha256':sha(checkpoint)}
    continuation=copy.deepcopy(value);continuation.update(initial_steps=6000,completed_steps=12000)
    continuation['checkpoint_records']=[dict(value['checkpoint_records'][-1],step=12000)]
    cp=folder/'truth_order_continuation.json';write_new(cp,continuation)
    cj=dict(job,target_steps=12000)
    drift_rejections=[]
    for field in ['prediction_sha256','prediction_array_sha256','query_ids_sha256']:
        bad=dict(anchor);bad[field]='0'*64
        try:
            scorer.score(cp,cj,folder,6000,1,FixtureFiles(None),bad)
            raise RuntimeError('anchor drift scored')
        except AssertionError:drift_rejections.append(field)
        assert calls==[]
    all_pass=FixtureFiles(None)
    try:
        scorer.score(full,job,folder,0,1,all_pass,None)
        raise RuntimeError('forbidden truth fixture returned')
    except AssertionError as error:assert str(error)=='truth touched'
    assert all_pass.audited==[0,500,2000,6000] and calls==['repeat_f0_inner']
    return {'early_audit_failure_truth_calls':0,'late_audit_failure_truth_calls':0,
        'continuation_anchor_drift_truth_calls':0,'anchor_drift_rejections':drift_rejections,
        'all_checkpoint_gates_pass_before_single_truth_access':True,
        'no_real_truth_file_read':True,'saved_state_and_GPU_decoder_stubbed_for_order_check':True}


def child(freeze_path,runtime):
    f=read(freeze_path);transport=MockTransport(f,sha(freeze_path));scorer=AggregateMockScorer(sha(freeze_path))
    controller=PolicyController(freeze_path,runtime,transport,scorer,simulation=True)
    state=controller.run(max_ticks=2)
    assert state['active_workers']==8 and not state['completed_feedback_receipts']
    binding=sorted((Path(runtime)/'private_state').glob('*.json'))[-1]
    write_new(Path(runtime)/'CHILD_RECOVERY_BINDING.json',{'binding_path':str(binding),'binding_sha256':sha(binding)})


def prelaunch_and_recovery_checks(folder, fp):
    f=read(fp);transport=MockTransport(f,sha(fp));scorer=AggregateMockScorer(sha(fp))
    c=PolicyController(fp,folder/'prelaunch_runtime',transport,scorer,simulation=True);c.initialize()
    ap=folder/'prelaunch_actions.json';next_actions(fp,c.current_path,ap);original=read(ap)
    rejected=[]
    for case in ['policy_identity','duplicate_chain','stale_prefix','unsupported_target','slot_cap','budget_cap']:
        action=copy.deepcopy(original); prior=c.current_path
        if case=='policy_identity':action['policy_code_sha256']='0'*64
        elif case=='duplicate_chain':action['continue_segments'].append(copy.deepcopy(action['continue_segments'][0]))
        elif case=='stale_prefix':action['continue_segments'][0]['completed_updates_at_decision']=500
        elif case=='unsupported_target':action['continue_segments'][0]['action']['target']=500
        elif case=='slot_cap':
            extra=copy.deepcopy(action['continue_segments'][0]);chosen={p['chain'] for p in action['continue_segments']}
            extra['chain']=next(n for n in f['initial_jobs'] if n not in chosen);action['continue_segments'].append(extra)
        elif case=='budget_cap':
            state=c.state();state['reserved_updates']=f['total_update_budget']
            altered=folder/'prelaunch_budget_state.json';write_new(altered,state);c.current_path=altered
            action['scheduler_input_sha256']=sha(altered)
        path=folder/('rejected_prelaunch_'+case+'.json');write_new(path,action)
        try:c.consume(path);raise RuntimeError('malformed action launched')
        except AssertionError:rejected.append(case)
        finally:c.current_path=prior
        assert transport.launched==[] and not list((c.runtime/'dispatch_intents').glob('*.json'))
    # Source and gate failures are checked on the public recovery entry point,
    # before authorization/identity files are even accessed.
    worker_names=['source/__init__.py','source/packet_contract.py','source/model.py','source/engine.py',
                  'research_worker.py','cuda_contract_gate.py']
    controller_names=['policy_controller.py','native_transport.py','local_scalar_scorer.py','check_policy_controller.py']
    worker_hashes={n:sha(HERE/n) for n in worker_names}
    gates={}
    for name in ['root_review','engineering_cuda','deployment']:
        path=folder/('RECOVERY_GATE_'+name+'.json')
        write_new(path,{'passed':True,'worker_source_hashes':worker_hashes,
            'live_research_launch_authorized':True,'engineering_fixture_only':True})
        gates[name]={'path':str(path),'sha256':sha(path)}
    class UnusedLive:
        simulation_only=False
    recovery_rejected=[]
    for case in ['changed_controller_source','changed_gate_identity']:
        manifest=copy.deepcopy(f)
        for key in ['policy_name','policy_code_sha256','policy_decision_sha256','policy_code_manifest_sha256',
                    'policy_history_sha256','policy_critic_sha256','policy_checks_sha256']:
            manifest.pop(key,None)
        manifest.update(integration_fixture_only=False,research_authorized=True,
            controller_source_hashes={n:sha(HERE/n) for n in controller_names},worker_source_hashes=worker_hashes,
            gates=copy.deepcopy(gates),worker_choice={'engineering_evidence_sha256':gates['engineering_cuda']['sha256'],
                'measured_useful_throughput_choice':True,'chosen_workers':8})
        if case=='changed_controller_source':manifest['controller_source_hashes']['policy_controller.py']='0'*64
        else:manifest['gates']['engineering_cuda']['sha256']='0'*64
        path=folder/('RECOVERY_REJECT_FREEZE_'+case+'.json');prepare_future_freeze(manifest,path)
        runtime=folder/('never_claimed_'+case)
        bad=PolicyController(path,runtime,UnusedLive(),UnusedLive(),simulation=False)
        try:bad.recover(folder/'absent_authorization.json',folder/'absent_binding.json');raise RuntimeError('bad recovery accepted')
        except AssertionError:recovery_rejected.append(case)
        assert not runtime.exists()
    return {'rejected_before_any_native_launch':rejected,'native_launch_calls':0,
            'recovery_rejected_before_identity_claim':recovery_rejected}


def unknown_recovery_check_only():
    """Supplement the existing passed checks; do not repeat training/flow fixtures."""
    import psutil
    base=HERE/'POLICY_CONTROLLER_CHECKS_202ea4eebca7440680b14017916328fa.json'
    prior=read(base)
    assert prior['passed'] and prior['simulation_only']
    for name in ['policy_controller.py','native_transport.py','local_scalar_scorer.py']:
        assert sha(HERE/name)==prior['source_hashes'][name]
    folder=HERE/'controller_checks'/uuid.uuid4().hex;folder.mkdir(parents=True)
    fp=fixture(folder);f=read(fp)
    rejected=[]
    for case in ['prior_controller_AccessDenied','prior_recovery_claim_AccessDenied']:
        transport=MockTransport(f,sha(fp));scorer=AggregateMockScorer(sha(fp))
        c=PolicyController(fp,folder/case,transport,scorer,simulation=True);c.initialize()
        binding=sorted((c.runtime/'private_state').glob('*.json'))[-1]
        auth=folder/(case+'_AUTHORIZATION_SIMULATION.json')
        write_new(auth,{'schema':'model_dream_explicit_recovery_authorization_v1','approved_by_root':True,
            'source_freeze_sha256':sha(fp),'binding_sha256':sha(binding),'simulation_only':True})
        recorded=read(c.runtime/'CONTROLLER_IDENTITY.json')['process_identity']['pid']
        prior_claim=None
        if case=='prior_recovery_claim_AccessDenied':
            prior_claim=c.runtime/'recovery_claims/SIMULATED_PRIOR_UNKNOWN.json'
            write_new(prior_claim,{'simulation_only':True,'process_identity':
                {'pid':987654,'created':0,'exe':'unknown','cmdline':['unknown']}})
        authority_sha=sha(c.runtime/'CONTROLLER_CURRENT_AUTHORITY.json')
        before=set((c.runtime/'recovery_claims').glob('*.json'))
        original_process=psutil.Process
        def unknown_process(pid=None):
            if pid==recorded:
                if prior_claim is None:raise psutil.AccessDenied(pid)
                raise psutil.NoSuchProcess(pid)
            if pid==987654:raise psutil.AccessDenied(pid)
            return original_process(pid)
        psutil.Process=unknown_process
        try:
            c.recover(auth,binding)
            raise AssertionError('Unknown prior identity allowed recovery')
        except RuntimeError as error:
            assert 'status unknown; recovery denied' in str(error)
            rejected.append(case)
        finally:psutil.Process=original_process
        assert set((c.runtime/'recovery_claims').glob('*.json'))==before
        assert sha(c.runtime/'CONTROLLER_CURRENT_AUTHORITY.json')==authority_sha
        assert transport.launched==[]
    summary=copy.deepcopy(prior)
    summary.update(schema='model_dream_policy_controller_engineering_checks_v2',
        base_checks={'path':str(base),'sha256':sha(base),'not_rerun':True},
        supplemental_fixture_path=str(folder),
        unknown_recovery={'rejections':rejected,'new_identity_claims':0,'native_launch_calls':0,
            'authority_pointer_changed':False,'identity_errors_injected_for_engineering_fixture_only':True},
        source_hashes={name:sha(HERE/name) for name in prior['source_hashes']})
    path=HERE/('POLICY_CONTROLLER_CHECKS_v2_'+folder.name+'.json');write_new(path,summary)
    print(json.dumps({'path':str(path),'sha256':sha(path),'source_hashes':summary['source_hashes'],
        'unknown_recovery':summary['unknown_recovery']},ensure_ascii=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('--fixture-child',action='store_true');p.add_argument('--freeze');p.add_argument('--runtime')
    p.add_argument('--unknown-recovery-only',action='store_true')
    args=p.parse_args()
    if args.unknown_recovery_only:return unknown_recovery_check_only()
    if args.fixture_child:return child(args.freeze,args.runtime)
    assert str(Path(sys.executable).resolve()).lower()==r'd:\python\python.exe' and sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    folder=HERE/'controller_checks'/uuid.uuid4().hex;folder.mkdir(parents=True)
    fp=fixture(folder);runtime=folder/'runtime'
    r=subprocess.run([str(Path(sys.executable)),'-X','utf8','-B',str(Path(__file__)),
        '--fixture-child','--freeze',str(fp),'--runtime',str(runtime)],capture_output=True,timeout=60,shell=False)
    assert r.returncode==0,r.stderr.decode('utf-8','replace')
    binding=read(runtime/'CHILD_RECOVERY_BINDING.json')
    auth=folder/'RECOVERY_AUTHORIZATION_SIMULATION.json'
    write_new(auth,{'schema':'model_dream_explicit_recovery_authorization_v1','approved_by_root':True,
        'source_freeze_sha256':sha(fp),'binding_sha256':binding['binding_sha256'],'simulation_only':True})
    f=read(fp);transport=MockTransport(f,sha(fp));scorer=AggregateMockScorer(sha(fp))
    controller=PolicyController(fp,runtime,transport,scorer,simulation=True)
    controller.recover(auth,binding['binding_path'])
    assert controller.current_path==Path(read(binding['binding_path'])['state_path'])
    assert transport.launched==[], 'Recovery must not restart managed children'
    state=controller.run()
    assert state['active_workers']==0 and state['reserved_updates']==96000
    assert len(state['completed_feedback_receipts'])==12
    assert sum(c['status']=='invalid_execution_preserved' for c in state['chains'])==3
    assert all(not c['points'] for c in state['chains'] if c['status']=='invalid_execution_preserved')
    assert sum(c['status']=='stop_retaining_incumbent' for c in state['chains'])==3
    assert sum(c['status']=='administrative_cap' for c in state['chains'])==3
    assert state['structural_branch_request_receipt']['unobserved_score'] is None
    assert len(transport.launched)==7  # One pending first segment + six deep continuations after recovery.
    summary={'schema':'model_dream_policy_controller_engineering_checks_v1','passed':True,
        'simulation_only':True,'live_policy_adopted':False,'actual_research_GPU_dispatch':False,
        'exact_policy_hooks_consumed':True,'mock_completed_segments':12,'mock_invalid_segments':3,
        'mock_reserved_updates':96000,'mock_initial_active_workers':8,'terminal_receipt_waits_for_identity_exit':True,
        'unknown_child_identity_never_releases_slot_or_reads_feedback':True,
        'immutable_state_recovery_from_actually_ended_local_child':True,'managed_children_not_relaunched_on_recovery':True,
        'latest_terminal_checkpoint_only_used_for_mock_resume':True,'invalid_execution_has_no_metric_reward':True,
        'structural_request_has_no_invented_score':True,'no_metric_label_file_read_in_mock_flow':True,
        'no_SSH_or_API_calls_in_checks':True,'ownership':ownership_check(folder),'truth_gate':truth_gate_check(folder),
        'prelaunch_and_recovery':prelaunch_and_recovery_checks(folder,fp),
        'policy_decision_sha256':f['policy_decision_sha256'],'fixture_path':str(folder),
        'source_hashes':{n:sha(HERE/n) for n in ['policy_controller.py','native_transport.py','local_scalar_scorer.py','check_policy_controller.py']}}
    write_new(folder/'CHECKS.json',summary)
    current=HERE/('POLICY_CONTROLLER_CHECKS_'+folder.name+'.json');write_new(current,summary)
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
