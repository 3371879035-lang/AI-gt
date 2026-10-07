"""Only new native-interface fixtures; does not rerun the prior 14 tests.

One owned short-lived helper proves argv/identity recording. All controller
receipts are explicitly synthetic; zero training/backward/GPU/SSH operations.
"""
from __future__ import annotations
import copy
import hashlib
import json
import subprocess
import sys
import time
import unittest
from pathlib import Path, PurePosixPath
from unittest.mock import patch
import psutil
import stage_controller as core
from control_schema import SCOPES, ARMS, STUDY_KEYS, digest, file_sha, ContractError
from native_transport import NativeTransport, own_launch_source, own_status_source
from runtime_adapter import NativeRuntime, MirroredStageController, write_once

HERE=Path(__file__).resolve().parent
FIX=HERE/('runtime_native_fixture_%d'%time.time_ns())
FIX.mkdir()


def contract():
    hashes={k:digest('SYNTHETIC:'+k) for k in STUDY_KEYS}
    scope={k:digest('SYNTHETIC:'+k) for k in ('FIT_features_sha256','FIT_targets_sha256',
        'ordered_FIT_ids_sha256','query_features_sha256','ordered_query_ids_sha256')}
    return dict(schema='feature_stage_study_contract_v1',simulation_only=True,
        study_binding=hashes,scopes={s:copy.deepcopy(scope) for s in SCOPES},
        seeds={s:42 for s in SCOPES},max_workers=8,threads_per_worker=2,SSL_target=6000,
        head_targets=[6000,12000,20000],policy_source_sha256=digest('SYNTHETIC:policy'),
        local_scorer_source_sha256=file_sha(HERE/'local_scorer.py'),
        runtime_output_root='/home/ubuntu/feature_contrastive_v1_fixture/workers',
        environment_contract=dict(path='/home/ubuntu/feature_contrastive_v1_fixture/env.json',sha256=digest('SYNTHETIC:env')),
        stage_capsules={s:{a:dict(path='/home/ubuntu/feature_contrastive_v1_fixture/caps/'+s+'/'+a,
            manifest_sha256=digest('SYNTHETIC:'+s+a)) for a in ('ssl','head')} for s in SCOPES},
        T2_reference_bindings={s:dict(prediction_sha256=digest('SYNTHETIC:pred'),
            source_result_sha256=digest('SYNTHETIC:result'),saved_audit_sha256=digest('SYNTHETIC:audit'),
            ordered_FIT_ids_sha256=scope['ordered_FIT_ids_sha256'],
            ordered_query_ids_sha256=scope['ordered_query_ids_sha256']) for s in SCOPES})


class FakeTransport:
    simulation_only=True
    remote_root=PurePosixPath('/home/ubuntu/feature_contrastive_v1_fixture')
    def __init__(self,mirror):self.local_mirror=Path(mirror).resolve();self.launches=[]
    def local_path(self,p):
        rel=PurePosixPath(p).relative_to(self.remote_root)
        return self.local_mirror/Path(*rel.parts)
    def aggregate_resources(self):return dict(free_RAM_bytes=8*1024**3)
    def statuses(self,managed):
        return {k:dict(alive=True,identity_status='own_identity_exact') for k in managed}
    def launch_worker(self,intent):
        self.launches.append(digest(intent))
        return dict(kind='worker',intent_sha256=digest(intent),actually_launched=True,
            output=intent['output_dir'],process_identity=dict(pid=900000+len(self.launches),
                create_time=100.,exe='SYNTHETIC_NOT_EXECUTABLE',cmdline=['SYNTHETIC_NOT_LAUNCHED']))


class NativeTests(unittest.TestCase):
    def test_exact_real_cli_and_POSIX_intent_composition(self):
        c=contract();t=FakeTransport(FIX/'posix_mirror')
        controller=MirroredStageController(c,t.local_mirror,t)
        old=core.Path;intent=controller.plan_next_intents()[0]
        self.assertIs(core.Path,old)
        self.assertTrue(intent['output_dir'].startswith('/home/ubuntu/'))
        self.assertNotIn('\\',intent['output_dir'])
        native=NativeTransport.__new__(NativeTransport)
        native.settings=dict(remote_python='/actual/venv/bin/python',remote_freeze=str(t.remote_root/'FREEZE.json'),device='cuda:0')
        native.remote_root=t.remote_root
        argv=native.worker_argv(intent,str(t.remote_root/'intent.json'),'e'*64)
        self.assertEqual(argv[:4],['/actual/venv/bin/python','-X','utf8','-B'])
        self.assertEqual(argv[5:],['--intent',str(t.remote_root/'intent.json'),'--intent-sha','e'*64,
            '--freeze',str(t.remote_root/'FREEZE.json'),'--freeze-sha',c['study_binding']['freeze_sha256'],
            '--device','cuda:0'])

    def test_audit_failure_exact_filename_and_PID_reuse_short_circuit(self):
        out=FIX/'audit_fail'/'AUDIT.json';out.parent.mkdir()
        failed=out.with_name(out.name+'.FAILED.json');failed.write_text('{"synthetic":true}')
        managed=[dict(id='audit:toy',kind='audit',output=str(out),
            process_identity=dict(pid=9100000,create_time=100.,exe='SYNTHETIC',cmdline=['SYNTHETIC']))]
        calls=[]
        class Reused:
            def __init__(self,pid):calls.append('own_recorded_PID')
            def create_time(self):calls.append('create_time');return 101.
            def exe(self):raise AssertionError('Must not read reused PID executable')
            def cmdline(self):raise AssertionError('Must not read reused PID argv')
        with patch.object(psutil,'Process',Reused),patch('builtins.print') as printed:
            exec(own_status_source(managed),{})
        result=json.loads(printed.call_args.args[0])['audit:toy']
        self.assertEqual(result['failed']['path'],str(failed))
        self.assertEqual(result['failed']['sha256'],file_sha(failed))
        self.assertEqual(result['identity_status'],'PID_reused')
        self.assertEqual(calls,['own_recorded_PID','create_time'])

    def test_remote_artifact_mapping_preserves_receipt_and_resume_parent(self):
        c=contract();t=FakeTransport(FIX/'preserved_mirror');t.local_mirror.mkdir()
        controller=MirroredStageController(c,t.local_mirror,t)
        remote=str(t.remote_root/'terminal.pt');local=t.local_path(remote)
        local.write_bytes(b'SYNTHETIC_NOT_MODEL')
        ref=dict(path=remote,sha256=file_sha(local),complete_state_sha256=digest('toycomplete'))
        prediction=dict(path=remote,sha256=file_sha(local),ordered_query_ids_sha256='a'*64)
        original=write_once(t.local_mirror/'RESULT.json',dict(terminal_checkpoint=ref,prediction=prediction))
        raw=Path(original['path']).read_bytes()
        for name,chain in controller.state['chains'].items():
            chain['head_steps']=6000;chain['head_terminal']=copy.deepcopy(ref)
            chain['stage_receipts']['head:6000']=dict(audit_passed=True,
                terminal_checkpoint=copy.deepcopy(ref),prediction=copy.deepcopy(prediction))
        views=controller.scoring_inputs(6000)
        self.assertEqual(views[0]['execution']['terminal_checkpoint']['path'],str(local))
        self.assertEqual(controller.state['chains'][views[0]['chain_id']]['head_terminal']['path'],remote)
        self.assertEqual(Path(original['path']).read_bytes(),raw)
        self.assertEqual(controller._artifact(ref),local)
        with self.assertRaises(ValueError):t.local_path('/other/terminal.pt')

    def test_minimal_download_excludes_intermediate_pt_preserves_full_remote_audit_contract(self):
        native=NativeTransport.__new__(NativeTransport);seen=[]
        native.fetch=lambda path,sha:seen.append(path)
        terminal=dict(path='/own/end.pt',sha256='a'*64)
        result=dict(terminal_checkpoint=terminal,prediction=dict(path='/own/end.npz',sha256='b'*64),
            checkpoint_records=[dict(step=0,checkpoint=dict(path='/own/zero.pt',sha256='c'*64),
                FIT_decode=dict(path='/own/FIT_0.npz',sha256='d'*64),
                statistics=dict(path='/own/stats_0.json',sha256='e'*64),prediction=None),
                dict(step=6000,checkpoint=terminal,statistics=dict(path='/own/stats_6000.json',sha256='f'*64),
                prediction=dict(path='/own/end.npz',sha256='b'*64))])
        before=copy.deepcopy(result)
        count=native.fetch_admission_artifacts(result)
        self.assertEqual(count,4)
        self.assertNotIn('/own/zero.pt',seen);self.assertNotIn('/own/FIT_0.npz',seen)
        self.assertEqual(result,before)
        self.assertEqual(len(result['checkpoint_records']),2)

    def test_restored_issued_live_helper_tokens_do_not_relaunch(self):
        c=contract();cref=write_once(FIX/'synthetic_contract.json',c)
        run=HERE/('runtime_synthetic_resume_fixture_%d'%time.time_ns())
        config=dict(schema='feature_native_runtime_config_v1',simulation_only=True,contract=cref,
            source_hashes={n:file_sha(HERE/n) for n in ('stage_controller.py','control_schema.py','local_scorer.py')},
            native_source_hashes={n:file_sha(HERE/n) for n in ('native_transport.py','runtime_adapter.py')},
            run_directory=str(run),allowed_workspace=str(HERE),transport={},
            reference_records={},private_metric_bindings={})
        fake=FakeTransport(run/'mirror')
        runtime=NativeRuntime(config,digest(config),fixture_transport=fake)
        runtime.tick();self.assertEqual(len(fake.launches),8)
        snapshot=runtime.persist('synthetic_explicit_restore_fixture')
        raw=json.loads(Path(snapshot['path']).read_text())
        resumed=NativeRuntime(config,digest(config),fixture_transport=fake,snapshot=raw)
        resumed.tick();self.assertEqual(len(fake.launches),8)
        self.assertEqual(len(resumed.state['attempted_launches']),8)
        self.assertEqual(resumed.summary()['audited_head_updates'],0)
        changed=copy.deepcopy(config);changed['native_source_hashes']['native_transport.py']='a'*64
        with self.assertRaises(ContractError):NativeRuntime(changed,digest(changed),fixture_transport=fake,snapshot=raw)

    def test_one_actual_owned_native_helper_argv_and_normal_exit_not_training(self):
        helper=FIX/'OWN_SYNTHETIC_HELPER.py'
        helper.write_text('import time\ntime.sleep(2)\n',encoding='utf-8')
        freeze=FIX/'HELPER_FREEZE.json';freeze.write_text('{"synthetic":true}')
        inputfile=FIX/'HELPER_INTENT.json';inputfile.write_text('{"synthetic":true}')
        argv=[sys.executable,'-X','utf8','-B',str(helper)]
        payload=dict(kind='worker',argv=argv,freeze_path=str(freeze),freeze_sha256=file_sha(freeze),
            input_path=str(inputfile),input_sha256=file_sha(inputfile),intent_sha256=digest('SYNTHETIC:helper'),
            output=str(FIX/'NEVER_A_RESEARCH_OUTPUT'),launch_dir=str(FIX/'own_launch_helper'),capsule_manifest=None)
        result=subprocess.run([sys.executable,'-X','utf8','-B','-'],input=own_launch_source(payload),
            text=True,encoding='utf-8',capture_output=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stderr)
        receipt=json.loads(result.stdout)
        self.assertEqual(receipt['process_identity']['cmdline'],argv)
        self.assertTrue(receipt['actually_launched'])
        identity=receipt['process_identity'];deadline=time.monotonic()+4
        while time.monotonic()<deadline:
            try:
                q=psutil.Process(identity['pid'])
                if q.create_time()!=identity['create_time'] or not q.is_running():break
            except psutil.NoSuchProcess:break
            time.sleep(.05)
        else:self.fail('Own bounded no-op child did not finish')
        self.assertTrue((FIX/'own_launch_helper'/'DRIVER.json').is_file())


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(NativeTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report=dict(schema='feature_native_adapter_engineering_gate_v1',simulation_only=True,
        passed=result.wasSuccessful(),checks_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        actual_owned_short_lived_noop_children=1,model_optimizer_updates=0,backward_calls=0,
        CUDA_calls=0,actual_FIT_research_updates=0,SSH_calls=0,prior14_tests_rerun=False,
        other_processes_enumerated=False,root_live_admission=False,fixture_root=str(FIX),
        source_hashes={name:file_sha(HERE/name) for name in ('native_transport.py','runtime_adapter.py','test_native_adapter.py')},
        reviewed_core_source_hashes={name:file_sha(HERE/name) for name in
            ('stage_controller.py','control_schema.py','local_scorer.py')})
    write_once(HERE/'NATIVE_ADAPTER_ENGINEERING_GATE.json',report)
    sys.exit(0 if result.wasSuccessful() else 1)
