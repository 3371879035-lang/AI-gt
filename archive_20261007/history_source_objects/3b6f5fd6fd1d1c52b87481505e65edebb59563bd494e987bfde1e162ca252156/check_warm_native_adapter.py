"""New-adapter synthetic mapping/ownership/recovery checks only; zero SSH/model.

Reuses the synthetic message builder, not its previous test suite. No driver
source is executed. Fake child identities and all 6000 counters are labelled
simulation and cannot enter the scientific production admission.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import sys
import unittest
import uuid
from pathlib import Path, PurePosixPath

import control_schema as s
import check_controller_contract as fakes
import warm_native_transport as transport
import warm_runtime_adapter as adapter

HERE=Path(__file__).resolve().parent
ROOT=HERE/('native_fixture_'+uuid.uuid4().hex)


class FakeTransport:
    simulation_only=True
    def __init__(self,fixture,mirror):
        self.fixture=fixture;self.mirror=mirror;self.records={};self.calls=[];self.audit_by_token={};self.mode='complete';self.serial=0
    def _identity(self,label):
        self.serial+=1;argv=['SYNTHETIC_NO_PROCESS',label]
        return {'pid':100+self.serial,'create_time':float(self.serial),'executable':'SYNTHETIC_NO_PROCESS',
                'argv':argv,'argv_sha256':s.digest(argv)}
    def _canon(self,value):
        if isinstance(value,list):return [self._canon(v) for v in value]
        if not isinstance(value,dict):return value
        out={k:self._canon(v) for k,v in value.items()}
        if 'path' in out and isinstance(out['path'],str) and not out['path'].startswith('/'):
            p=Path(out['path']).resolve()
            if p.is_relative_to(self.mirror.local_root):out['path']=str(self.mirror.remote_root/PurePosixPath(p.relative_to(self.mirror.local_root).as_posix()))
        return out
    def _launch(self,kind,intent,identity,output):
        token=s.digest(intent);key=kind+':'+token
        launch={'schema':'warm_native_launch_receipt_v1','simulation_only':True,'launch_accepted':True,
            'actually_launched':False,'intent_sha256':token,'kind':kind,'identity':identity,'argv':identity['argv'],
            'input_sha256':s.digest('synthetic_file'),'freeze_sha256':intent['study_binding']['freeze_sha256'],
            'output_dir':output,'launch_dir':str(self.mirror.remote_root/'launches'/key.replace(':','_'))}
        self.calls.append(key);return launch
    def launch_worker(self,intent):
        local=copy.deepcopy(intent);local['output_dir']=str(self.mirror.path(intent['output_dir']))
        result,rr,audit,ar=self.fixture.result_and_audit(local)
        result['intent_sha256']=s.digest(intent);result['identity']=self._identity(intent['chain_id'])
        result=self._canon(result)
        rr=adapter.write_once(self.mirror.path(intent['output_dir'])/'CANONICAL_RESULT.json',result)
        canonical_rr=self._canon(rr);token=s.digest(intent)
        audit['intent_sha256']=token;audit['worker_receipt_sha256']=canonical_rr['sha256'];audit['identity']=self._identity('fresh_'+intent['chain_id'])
        self.audit_by_token[token]=self._canon(audit)
        self.records['worker:'+token]={'result':canonical_rr,'alive':False,'identity_status':'confirmed_absent'}
        return self._launch('worker',intent,result['identity'],intent['output_dir'])
    def launch_audit(self,intent,result_ref):
        token=s.digest(intent);audit=self.audit_by_token[token]
        output=str(PurePosixPath(self.fixture.contract['runtime_output_root'])/'saved_audits'/token)
        ar=adapter.write_once(self.mirror.path(output)/'AUDIT.json',audit)
        self.records['audit:'+token]={'audit':self._canon(ar),'alive':False,'identity_status':'confirmed_absent'}
        return self._launch('audit',intent,audit['identity'],output)
    def statuses(self,managed):
        out={}
        for key in managed:
            out[key]=copy.deepcopy(self.records[key])
            if self.mode=='unknown':out[key].update(alive=None,identity_status='unknown')
            if self.mode=='PID_reused':out[key].update(alive=False,identity_status='PID_reused')
        return out
    def fetch(self,path,sha):
        p=self.mirror.path(path);s.require(p.is_file() and s.file_sha(p)==sha,'Synthetic mirror bytes');return p
    def raw_json(self,ref):return s.read_json(self.fetch(ref['path'],ref['sha256']))
    def fetch_worker_artifacts(self,r):
        for point in r['checkpoint_records']:
            for ref in (point['checkpoint'],point['FIT_decode'],point['statistics']):self.fetch(ref['path'],ref['sha256'])
        self.fetch(r['scalar_trace']['path'],r['scalar_trace']['sha256'])
    def fetch_audit_artifacts(self,r):
        for p in r['saved_points']:self.fetch(p['query_prediction']['path'],p['query_prediction']['sha256'])


class NativeFixture:
    def __init__(self,label):
        self.f=fakes.Fixture('native_'+label+'_'+uuid.uuid4().hex);self.remote='/home/synthetic/followup_model_proposal_v1_runtime'
        run=HERE/('runtime_warm_fixture_'+uuid.uuid4().hex);fixed={}
        def project(value):
            if isinstance(value,list):return [project(v) for v in value]
            if not isinstance(value,dict):return value
            out={k:project(v) for k,v in value.items()}
            if 'path' in out and isinstance(out['path'],str) and not out['path'].startswith('/'):
                local=out['path'];logical=self.remote+'/fixed/'+s.digest(local)+'/'+Path(local).name
                fixed[logical]=local;out['path']=logical
            return out
        contract=project(self.f.contract);contract['runtime_output_root']=self.remote+'/outputs'
        self.f.contract=contract
        self.policy={'schema':'warm_artifact_mirror_policy_v1','remote_root':self.remote,'local_mirror':str(run/'mirror'),
            'allowed_workspace':str(HERE.parents[3]),'fixed_paths':fixed}
        # allowed workspace is D:\AI+钢铁, not any third-party workspace.
        self.policy['allowed_workspace']=str(Path(r'D:\AI+钢铁'))
        policy_ref=fakes.write(self.f.root/'MIRROR_POLICY.json',self.policy)
        contract_ref=fakes.write(self.f.root/'CANONICAL_CONTRACT.json',contract)
        refs_ref=fakes.write(self.f.root/'LOCAL_T2_RECORDS.json',project(self.f.references))
        # Add T2 record aliases before binding the policy.
        policy_ref=fakes.write(self.f.root/'MIRROR_POLICY_FINAL.json',self.policy)
        helper=fakes.blob(self.f.root/'pinned_NO_SSH.py',b'SSH_OPTIONS=[]\nHOST="SYNTHETIC"\n')
        self.config={'schema':'warm_native_runtime_config_v1','contract':contract_ref,
            'source_hashes':{n:s.file_sha(HERE/n) for n in adapter.CORE_NAMES},
            'native_source_hashes':{n:s.file_sha(HERE/n) for n in adapter.NATIVE_NAMES},
            'mirror_policy':policy_ref,'transport':{'remote_root':self.remote,'remote_python':'/synthetic/python',
                'remote_freeze':self.remote+'/FREEZE.json','task_remote':helper,'device':'cuda:0'},
            'metric_bindings':self.f.bindings_ref,'T2_reference_records':refs_ref,'run_directory':str(run)}
        self.config_ref=fakes.write(self.f.root/'NATIVE_CONFIG.json',self.config)
        self.mirror=adapter.ArtifactMirror(self.policy);self.transport=FakeTransport(self.f,self.mirror)
        self.runtime=adapter.NativeRuntime(self.config,self.config_ref['sha256'],fixture_transport=self.transport)


class NativeChecks(unittest.TestCase):
    def test_canonical_contract_receipts_and_all12_scoring(self):
        f=NativeFixture(self._testMethodName);contract_before=Path(f.config['contract']['path']).read_bytes()
        for unused in range(8):
            f.runtime.tick()
            if f.runtime.state['closed'] or f.runtime.state['attention']:break
        self.assertIsNone(f.runtime.state['attention']);self.assertTrue(f.runtime.state['closed'])
        self.assertEqual(f.runtime.controller.state['new_audited_updates'],72000)
        self.assertEqual(len(f.transport.calls),24) # Only synthetic worker+audit metadata calls.
        self.assertEqual(Path(f.config['contract']['path']).read_bytes(),contract_before)
        for chain in f.runtime.controller.state['chains'].values():
            self.assertTrue(chain['worker_receipt']['path'].startswith('/home/synthetic/'))
            self.assertTrue(chain['saved_audit']['path'].startswith('/home/synthetic/'))
        restored=adapter.NativeRuntime(f.config,f.config_ref['sha256'],fixture_transport=f.transport,
            snapshot=s.read_json(s.read_json(f.runtime.run_dir/'LATEST.json')['path']))
        calls=len(f.transport.calls);restored.tick();self.assertEqual(len(f.transport.calls),calls)

    def test_unknown_identity_holds_slots_no_dead_guess_no_relaunch(self):
        f=NativeFixture(self._testMethodName);f.runtime.tick();f.transport.mode='unknown'
        for unused in range(2):f.runtime.tick()
        self.assertEqual(len(f.transport.calls),8);self.assertEqual(f.runtime.controller.state['new_audited_updates'],0)
        self.assertIsNone(f.runtime.controller.state['gate'])
        self.assertTrue(all(c['score'] is None for c in f.runtime.controller.state['chains'].values()))
        self.assertIsNone(f.runtime.state['attention'])

    def test_PID_reuse_receipt_is_attention_not_model_reward(self):
        f=NativeFixture(self._testMethodName);f.runtime.tick();f.transport.mode='PID_reused';f.runtime.tick()
        self.assertIsNotNone(f.runtime.state['attention']);self.assertFalse(f.runtime.state['attention']['treated_as_negative_model_reward'])
        self.assertEqual(f.runtime.controller.state['new_audited_updates'],0);self.assertEqual(len(f.transport.calls),8)

    def test_dead_restore_unknown_attempt_never_restarts(self):
        f=NativeFixture(self._testMethodName);intents=f.runtime.controller.plan_next_intents();i=intents[0];key='worker:'+s.digest(i)
        attempt={'kind':'worker','chain_id':i['chain_id'],'intent_sha256':s.digest(i),'outcome':'unknown'}
        f.runtime.state['attempted_launches'][key]=attempt
        f.runtime.persist('launch_attempt_recorded',{'key':key,'attempt':attempt})
        snapshot=s.read_json(s.read_json(f.runtime.run_dir/'LATEST.json')['path'])
        restored=adapter.NativeRuntime(f.config,f.config_ref['sha256'],fixture_transport=f.transport,snapshot=snapshot)
        restored.tick();self.assertIsNotNone(restored.state['attention']);self.assertEqual(f.transport.calls,[])

    def test_restore_never_attempted_audit_boundary_exactly_once(self):
        f=NativeFixture(self._testMethodName);f.runtime.tick()
        # Persist the real receipt boundary before its first synthetic audit attempt.
        key=next(iter(f.runtime.state['managed']));launch=f.runtime.state['managed'][key]
        row=f.transport.records[key];r=f.transport.raw_json(row['result']);chain=launch['chain_id']
        f.transport.fetch_worker_artifacts(r);f.runtime.controller.accept_worker_result(chain,row['result'])
        del f.runtime.state['managed'][key];f.runtime.persist('worker_complete_retained_slot',{'chain_id':chain,'ref':row['result']})
        snapshot=s.read_json(s.read_json(f.runtime.run_dir/'LATEST.json')['path'])
        restored=adapter.NativeRuntime(f.config,f.config_ref['sha256'],fixture_transport=f.transport,snapshot=snapshot)
        restored.tick();audit_key='audit:'+s.digest(restored.controller.state['chains'][chain]['intent'])
        self.assertEqual(f.transport.calls.count(audit_key),1);self.assertIsNone(restored.state['attention'])

    def test_missing_escape_and_native_state_injection_rejected(self):
        f=NativeFixture(self._testMethodName)
        with self.assertRaises(ValueError):f.mirror.path('/other_phase/unknown.json')
        missing=f.remote+'/unfetched.json'
        with self.assertRaises(ValueError):f.runtime.suite.schema.ref({'path':missing,'sha256':s.digest('unknown')},verify=True)
        f.runtime.tick();snapshot=s.read_json(s.read_json(f.runtime.run_dir/'LATEST.json')['path'])
        snapshot['state']['managed']={};snapshot['state_sha256']=s.digest(snapshot['state'])
        with self.assertRaises(ValueError):adapter.NativeRuntime(f.config,f.config_ref['sha256'],fixture_transport=f.transport,snapshot=snapshot)

    def test_driver_AST_inventory_output_owner_and_exact_flags(self):
        f=NativeFixture(self._testMethodName);i=f.runtime.controller.plan_next_intents()[0]
        intent_ref={'path':f.remote+'/intents/test.json','sha256':s.digest('fixture')}
        t=transport.NativeTransport(f.config['transport'],f.f.contract,f.mirror,fixture_runner=lambda source:{})
        argv=t.worker_argv(i,intent_ref)
        self.assertEqual(argv[1:4],['-X','utf8','-B']);self.assertIn('--intent-json',argv)
        payload=t._payload('audit',i,intent_ref,argv,f.remote+'/outputs/saved_audits/test')
        source=transport.own_launch_source(payload);ast.parse(source)
        self.assertIn("inputs.update({'query.pt','PARENT_QUERY_PREDICTION.npz'})",source)
        self.assertNotIn('out.mkdir(',source);self.assertIn('launch.mkdir(parents=True,exist_ok=False)',source)
        self.assertNotIn('process_iter',source);self.assertNotIn('.kill(',source)
        status=transport.own_status_source([]);ast.parse(status)
        self.assertIn("out/'AUDIT.json.FAILED.json'",status)


if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=False)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(NativeChecks))
    receipt={'schema':'warm_native_adapter_synthetic_gate_v1','simulation_only':True,'passed':result.wasSuccessful(),
        'tests_run':result.testsRun,'errors':len(result.errors),'failures':len(result.failures),
        'actual_SSH_calls':0,'actual_child_launches':0,'actual_model_constructions':0,'actual_GPU_contexts':0,
        'actual_AdamW_updates':0,'actual_backward_calls':0,'actual_query_truth_loads':0,
        'real_worker_model_integration_checked':False,'old_three_source_suite_repeated':False,
        'fake_6000_counters_only_synthetic_message_fields':True,
        'source_hashes':{n:s.file_sha(HERE/n) for n in (*adapter.CORE_NAMES,*adapter.NATIVE_NAMES,'check_warm_native_adapter.py')},
        'failure_details':[{'test':str(t),'traceback':trace} for t,trace in result.errors+result.failures],
        'fixture_receipts_preserved_under':str(ROOT)}
    print(json.dumps(fakes.write(ROOT/'RECEIPT.json',receipt),ensure_ascii=False))
    sys.exit(0 if result.wasSuccessful() else 1)
