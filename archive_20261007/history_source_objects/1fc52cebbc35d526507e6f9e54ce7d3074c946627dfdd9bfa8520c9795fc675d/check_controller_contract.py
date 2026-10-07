"""Necessary synthetic protocol checks. No model, Torch, GPU, or real labels.

All 6000 counters below are synthetic message fields, not executed updates.
The fixture cannot pass a production admission or supply scientific evidence.
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import unittest
import uuid
from pathlib import Path

import numpy as np

import control_schema as s
from adaptation_controller import AdaptationController, compute_gate
from local_scorer import LocalTruthProvider, score_completed_batch

BASE = Path(__file__).resolve().parent
RUN = BASE / ('synthetic_checks_'+uuid.uuid4().hex)
PROPOSAL = BASE.parent/'MODEL_SELECTED_FOLLOWUP_MECHANISM_PROPOSAL.json'
CLOSURE = BASE.parents[1]/'feature_contrastive_v1'/'ROOT_FULL_SAVED_CURVE_SCIENTIFIC_CLOSURE.json'


def write(path,value):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False),encoding='utf-8')
    return {'path':str(path),'sha256':s.file_sha(path)}


def blob(path,data):
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    return {'path':str(path),'sha256':s.file_sha(path)}


def npz(path,**arrays):
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True);np.savez(path,**arrays)
    return {'path':str(path),'sha256':s.file_sha(path)}


def identity(label):
    argv = ['synthetic_no_process',label]
    return {'pid':1,'create_time':2.0 if label.startswith('fresh_') else 1.0,
            'executable':'synthetic_no_process', 'argv':argv,'argv_sha256':s.digest(argv)}


class Fixture:
    def __init__(self,name,cap=8):
        self.root = RUN/name;self.root.mkdir(parents=True,exist_ok=False)
        source_refs = {}
        for n in sorted(s.WORKER_SOURCES):
            source_refs[n] = blob(self.root/'synthetic_source'/n,
                (BASE/n).read_bytes() if n=='control_schema.py' else ('# SYNTHETIC SOURCE ONLY '+n+'\n').encode())
        controller_refs = {n:{'path':str(BASE/n),'sha256':s.file_sha(BASE/n)}
            for n in ('control_schema.py','adaptation_controller.py','local_scorer.py')}
        env = write(self.root/'ENVIRONMENT.json',{'schema':'synthetic_no_runtime_v1','simulation_only':True})
        scopes = {};parents = {};initial = {};caps = {};auditcaps = {};t2_bindings = {};refs = {};truthrefs = {}
        self.ids = {};self.truth = {}
        oldstudy = {'freeze_sha256':s.OLD_FREEZE_SHA,'source_bundle_sha256':s.digest('synthetic_original_source')}
        oldsources = {n:s.digest('synthetic_original_'+n) for n in sorted(s.WORKER_SOURCES)}
        for fold,scope in enumerate(s.SCOPES):
            ids = np.array([scope+'_q'+str(k) for k in range(3)],dtype='U64')
            y = np.array([[100.0,20.0],[110.0,21.0],[90.0,19.0]],dtype=np.float64)
            self.ids[scope]=ids;self.truth[scope]=y
            scopes[scope] = {k:s.digest(scope+'_'+k) for k in sorted(s.SCOPE_KEYS)}
            scopes[scope]['ordered_query_ids_sha256']=s.ids_sha(ids.tolist())
            truthrefs[scope] = npz(self.root/'metric_only'/(scope+'.npz'),query_ids=ids,query_y=y)
            for pa in s.PARENT_ARMS:
                key = s.parent_key(scope,pa)
                ck = blob(self.root/'parents'/key/'step6000.pt',('SYNTHETIC checkpoint '+key).encode())
                complete = s.digest('synthetic_complete_'+key)
                result = write(self.root/'parents'/key/'RESULT.json',{
                    'schema':'feature_stage_worker_receipt_v1','status':'completed','stage':'head','arm':pa,
                    'scope':scope,'seed':20261003+fold,'stage_completed_steps':6000,
                    'study_binding':oldstudy,'scope_binding':scopes[scope],'source_hashes':oldsources,
                    'terminal_checkpoint':dict(ck,complete_state_sha256=complete)})
                audit = write(self.root/'parents'/key/'AUDIT.json',{
                    'schema':'feature_stage_saved_audit_v1','simulation_only':True,'passed':True,'optimizer_updates':0,
                    'query_truth_physically_absent':True,'worker_receipt_sha256':result['sha256'],
                    'terminal_checkpoint_sha256':ck['sha256'],'complete_state_sha256':complete})
                parents[key] = {'result':result,'saved_audit':audit,'checkpoint':ck,
                    'complete_state_sha256':complete,'original_study_binding':oldstudy,
                    'original_scope_binding':scopes[scope],'source_hashes':oldsources,'parent_arm':pa,
                    'seed':20261003+fold,'inherited_SSL_steps':6000,'inherited_head_steps':6000}
                initial[key] = {k:s.digest(key+'_'+k) for k in sorted(s.INITIAL_KEYS)}
                initial[key]['row_rng_sha256']=s.digest(scope+'_same_row_generator')
                caps[key] = {'path':str(self.root/'training_capsules'/key),'manifest_sha256':s.digest('training_'+key)}
                auditcaps[key] = {'path':str(self.root/'audit_capsules'/key),'manifest_sha256':s.digest('audit_'+key)}
            pred = npz(self.root/'T2'/scope/'prediction.npz',query_ids=ids,prediction=y*1.025)
            result = write(self.root/'T2'/scope/'RESULT.json',{'schema':'synthetic_T2_result','simulation_only':True})
            audit = write(self.root/'T2'/scope/'AUDIT.json',{'schema':'synthetic_T2_audit','simulation_only':True})
            binding = {'prediction_sha256':pred['sha256'],'source_result_sha256':result['sha256'],
                'saved_audit_sha256':audit['sha256'],'ordered_FIT_ids_sha256':scopes[scope]['ordered_FIT_ids_sha256'],
                'ordered_query_ids_sha256':scopes[scope]['ordered_query_ids_sha256']}
            proof = write(self.root/'T2'/scope/'ROOT_REFERENCE.json',{
                'schema':'feature_actual_sameFIT_T2_reference_admission_v1','simulation_only':True,
                'scope':scope,'reference_binding':binding,'actual_same_FIT_T2':True,
                'saved_source_recipe_ID_audit_passed':True,'source_recipe_version_sha256':s.digest('synthetic_T2_recipe')})
            t2_bindings[scope] = dict(binding,root_reference_admission_sha256=proof['sha256'])
            refs[scope] = {'prediction':pred,'source_result':result,'saved_audit':audit,'root_reference_admission':proof}
        bindings = write(self.root/'METRIC_BINDINGS.json',{'schema':'warm_adaptation_local_metric_bindings_v1',
            'simulation_only':True,'scopes':truthrefs})
        source_hashes = {n:r['sha256'] for n,r in source_refs.items()}
        b = {'proposal_sha256':s.PROPOSAL_SHA,'model_bundle_sha256':s.digest({n:source_hashes[n] for n in ('feature_model.py','adaptation_engine.py')}),
            'source_bundle_sha256':s.digest(source_hashes),'environment_sha256':env['sha256'],
            'freeze_sha256':s.digest('NO_ACTUAL_FREEZE_SYNTHETIC'),
            'old_root_closure_sha256':s.OLD_CLOSURE_SHA,'old_source_freeze_sha256':s.OLD_FREEZE_SHA,
            'raw_coordinate_amendment_sha256':'04ef3a782073c6b993af44a115e5a12b69831e120811e1a422492c1728e74c45'}
        self.contract = {'schema':'warm_adaptation_study_contract_v1','simulation_only':True,'study_binding':b,
            'scopes':scopes,'seeds':{scope:20261003+k for k,scope in enumerate(s.SCOPES)},
            'source_files':source_refs,'controller_source_files':controller_refs,'parents':parents,'initial_states':initial,
            'stage_capsules':caps,'audit_capsules':auditcaps,'environment_contract':env,
            'proposal':{'path':str(PROPOSAL),'sha256':s.PROPOSAL_SHA},
            'old_root_closure':{'path':str(CLOSURE),'sha256':s.OLD_CLOSURE_SHA},
            'future_freeze':None,'parent_transition_admission':None,'root_live_admission':None,
            'engine_admissions':{s.chain_id(scope,arm):None for scope in s.SCOPES for arm in s.ARMS},
            'max_workers':cap,'threads_per_worker':2,'runtime_output_root':str(self.root/'outputs'),
            'T2_reference_bindings':t2_bindings,'local_metric_bindings_sha256':bindings['sha256']}
        self.references = refs;self.bindings_ref = bindings
        self.controller = AdaptationController(self.contract)

    def provider(self):
        return LocalTruthProvider(self.bindings_ref,self.root,True)

    def result_and_audit(self,intent,arm_error=None):
        out = Path(intent['output_dir']);out.mkdir(parents=True,exist_ok=False)
        common = {k:copy.deepcopy(intent[k]) for k in s.COMMON_KEYS}
        records=[];points=[]
        errors = {'marginal_tether':.01,'marginal_plain':.02,'identity_tether':.03,'identity_plain':.04}
        for step in s.POINTS:
            cp = blob(out/('step_%06d.pt'%step),('SYNTHETIC no model '+intent['chain_id']+' '+str(step)).encode())
            checkpoint = dict(cp,complete_state_sha256=s.digest('synthetic_fullstate_'+intent['chain_id']+'_'+str(step)))
            FIT = npz(out/('step_%06d_FIT.npz'%step),synthetic_FIT_prediction=np.ones((2,2),dtype=np.float64))
            stats = write(out/('step_%06d_stats.json'%step),{'simulation_only':True,'FIT_loss':1.0})
            records.append({'step':step,'checkpoint':checkpoint,'FIT_decode':FIT,'statistics':stats})
            err = errors[intent['arm']] if arm_error is None else arm_error
            pred = npz(out/'fresh_synthetic_audit'/('step_%06d_query.npz'%step),
                query_ids=self.ids[intent['scope']],prediction=self.truth[intent['scope']]*(1.0+err))
            points.append({'step':step,'checkpoint_sha256':checkpoint['sha256'],
                'complete_state_sha256':checkpoint['complete_state_sha256'],'FIT_decode_sha256':FIT['sha256'],
                'statistics_sha256':stats['sha256'],
                'query_prediction':dict(pred,ordered_query_ids_sha256=intent['scope_binding']['ordered_query_ids_sha256'])})
        result = dict(common,schema='warm_adaptation_worker_receipt_v1',status='completed',
            intent_sha256=s.digest(intent),start_step=0,stage_completed_steps=6000,segment_updates=6000,
            optimizer_steps=6000,backward_calls=6000,inherited_SSL_steps=6000,inherited_head_steps=6000,
            ancestry_completed_steps=18000,elapsed_seconds=1.0,identity=identity(intent['chain_id']),
            source_hashes={n:r['sha256'] for n,r in self.contract['source_files'].items()},
            checkpoint_records=records,terminal_checkpoint=records[-1]['checkpoint'],
            scalar_trace=write(out/'SCALAR_TRACE.json',{'simulation_only':True,'samples':[]}),
            query_truth_physically_absent=True,query_features_physically_absent=True,query_metrics_computed=False,
            prediction=None,score=None,engineering_only=False,automatic_retry=False)
        result_ref = write(out/'RESULT.json',result)
        audit = dict(common,schema='warm_adaptation_saved_audit_v1',passed=True,intent_sha256=s.digest(intent),
            worker_receipt_sha256=result_ref['sha256'],stage_completed_steps=6000,
            optimizer_updates=0,backward_calls=0,identity=identity('fresh_'+intent['chain_id']),saved_points=points)
        audit.update({k:True for k in s.AUDIT_FLAGS})
        audit_ref = write(out/'fresh_synthetic_audit'/'AUDIT.json',audit)
        return result,result_ref,audit,audit_ref

    def finish(self,except_last_audit=False,arm_error=None):
        processed=[]
        while True:
            intents=self.controller.plan_next_intents()
            if not intents:break
            for i in intents:
                result,rr,audit,ar=self.result_and_audit(i,arm_error)
                self.controller.bind_child_identity(i['chain_id'],result['identity'])
                self.controller.accept_worker_result(i['chain_id'],rr)
                processed.append((i,result,rr,audit,ar))
                if not(except_last_audit and len(processed)==12):
                    self.controller.accept_saved_audit(i['chain_id'],ar)
        return processed


class ContractTests(unittest.TestCase):
    def fixture(self,cap=8):return Fixture(self._testMethodName,cap)

    def test_all_twelve_gate_score_idempotence_and_restore(self):
        f=self.fixture();items=f.finish();provider=f.provider()
        self.assertTrue(all(v['score'] is None for v in f.controller.state['chains'].values()))
        report=score_completed_batch(f.controller,f.references,provider)
        self.assertEqual(provider.loads,3);self.assertTrue(report['gate']['passed'])
        rr=write(f.root/'SCORING.json',report)
        self.assertTrue(f.controller.accept_scoring_receipt(rr))
        self.assertFalse(f.controller.accept_scoring_receipt(rr))
        self.assertFalse(f.controller.accept_worker_result(items[0][0]['chain_id'],items[0][2]))
        self.assertFalse(f.controller.accept_saved_audit(items[0][0]['chain_id'],items[0][4]))
        self.assertEqual(f.controller.state['new_audited_updates'],72000)
        self.assertTrue(f.controller.consume_model_decision('candidate_for_independent_confirmation'))
        self.assertEqual(f.controller.plan_next_intents(),[])
        restored=AdaptationController(f.contract).restore(f.controller.snapshot())
        self.assertEqual(restored.snapshot(),f.controller.snapshot())

    def test_late_twelfth_bad_audit_truth_zero(self):
        f=self.fixture();items=f.finish(except_last_audit=True);i,r,rr,a,ar=items[-1]
        a['passed']=False;bad=write(f.root/'last_BAD_AUDIT.json',a)
        with self.assertRaises(s.ContractError):f.controller.accept_saved_audit(i['chain_id'],bad)
        provider=f.provider()
        with self.assertRaises(s.ContractError):score_completed_batch(f.controller,f.references,provider)
        self.assertEqual(provider.loads,0);self.assertEqual(f.controller.state['new_audited_updates'],66000)
        self.assertEqual(f.controller.state['chains'][i['chain_id']]['status'],'result_received')

    def test_partial_result_keeps_slot(self):
        f=self.fixture(cap=1);i=f.controller.plan_next_intents()[0]
        r,rr,a,ar=f.result_and_audit(i);f.controller.bind_child_identity(i['chain_id'],r['identity'])
        r['stage_completed_steps']=500;bad=write(f.root/'PARTIAL.json',r)
        with self.assertRaises(s.ContractError):f.controller.accept_worker_result(i['chain_id'],bad)
        self.assertEqual(f.controller.plan_next_intents(),[])
        self.assertEqual(f.controller.state['new_audited_updates'],0)

    def test_parent_bytes_drift_zero_intents(self):
        f=self.fixture();p=f.contract['parents'][next(iter(f.contract['parents']))]['checkpoint']['path']
        Path(p).write_bytes(b'changed synthetic checkpoint')
        with self.assertRaises(s.ContractError):f.controller.plan_next_intents()
        self.assertTrue(all(v['intent'] is None for v in f.controller.state['chains'].values()))

    def test_initial_row_rng_drift_zero_intents(self):
        f=self.fixture();f.controller.contract['initial_states'][s.parent_key(s.SCOPES[0],s.PARENT_ARMS[0])]['row_rng_sha256']=s.digest('different')
        with self.assertRaises(s.ContractError):f.controller.plan_next_intents()
        self.assertEqual(f.controller.state['serial'],0)

    def test_production_without_new_admission_rejected(self):
        f=self.fixture();c=copy.deepcopy(f.contract);c['simulation_only']=False
        with self.assertRaises(s.ContractError):AdaptationController(c)

    def test_unknown_score_decision_and_12000_rejected(self):
        f=self.fixture();self.assertIsNone(f.controller.state['gate'])
        with self.assertRaises(s.ContractError):f.controller.consume_model_decision('stop')
        i=f.controller.plan_next_intents()[0];i['target_step']=12000
        with self.assertRaises(s.ContractError):s.validate_intent(i,f.contract)

    def test_all_points_required_no_terminal_substitute(self):
        f=self.fixture(cap=1);i=f.controller.plan_next_intents()[0]
        r,rr,a,ar=f.result_and_audit(i);f.controller.bind_child_identity(i['chain_id'],r['identity'])
        f.controller.accept_worker_result(i['chain_id'],rr)
        a['saved_points']=a['saved_points'][-1:];bad=write(f.root/'terminal_only_AUDIT.json',a)
        with self.assertRaises(s.ContractError):f.controller.accept_saved_audit(i['chain_id'],bad)

    def test_early_checkpoint_corruption_blocks_truth(self):
        f=self.fixture();items=f.finish();provider=f.provider()
        p=items[0][1]['checkpoint_records'][1]['FIT_decode']['path'];Path(p).write_bytes(b'changed')
        with self.assertRaises(s.ContractError):score_completed_batch(f.controller,f.references,provider)
        self.assertEqual(provider.loads,0)

    def test_T2_proof_drift_blocks_truth(self):
        f=self.fixture();f.finish();provider=f.provider()
        f.references[s.SCOPES[-1]]['root_reference_admission']['sha256']=s.digest('forged')
        with self.assertRaises(s.ContractError):score_completed_batch(f.controller,f.references,provider)
        self.assertEqual(provider.loads,0)

    def test_identity_mismatch_blocks_result(self):
        f=self.fixture(cap=1);i=f.controller.plan_next_intents()[0];r,rr,a,ar=f.result_and_audit(i)
        f.controller.bind_child_identity(i['chain_id'],identity('different_process'))
        with self.assertRaises(s.ContractError):f.controller.accept_worker_result(i['chain_id'],rr)
        self.assertEqual(f.controller.state['new_audited_updates'],0)

    def test_rehashed_snapshot_invented_score_rejected(self):
        f=self.fixture();snap=f.controller.snapshot()
        snap['state']['chains'][next(iter(snap['state']['chains']))]['score']={'joint_score':99.0}
        snap['state_sha256']=s.digest(snap['state'])
        with self.assertRaises(s.ContractError):AdaptationController(f.contract).restore(snap)

    def test_negative_gate_only_stop_no_rescue(self):
        f=self.fixture();f.finish(arm_error=.05);provider=f.provider()
        report=score_completed_batch(f.controller,f.references,provider);self.assertFalse(report['gate']['passed'])
        rr=write(f.root/'SCORING.json',report);f.controller.accept_scoring_receipt(rr)
        for decision in ('continue','deepen','candidate_for_independent_confirmation'):
            with self.assertRaises(s.ContractError):f.controller.consume_model_decision(decision)
        f.controller.consume_model_decision('stop');self.assertEqual(f.controller.plan_next_intents(),[])

    def test_duplicate_conflict_and_engineering_receipt_rejected(self):
        f=self.fixture(cap=1);i=f.controller.plan_next_intents()[0];r,rr,a,ar=f.result_and_audit(i)
        f.controller.bind_child_identity(i['chain_id'],r['identity']);f.controller.accept_worker_result(i['chain_id'],rr)
        r['elapsed_seconds']=2.0;different=write(f.root/'conflicting_RESULT.json',r)
        with self.assertRaises(s.ContractError):f.controller.accept_worker_result(i['chain_id'],different)
        r['engineering_only']=True
        with self.assertRaises(s.ContractError):s.validate_worker_receipt(i,r)

    def test_new_ancestry_counters_and_boolean_step_rejected(self):
        f=self.fixture(cap=1);i=f.controller.plan_next_intents()[0];r,rr,a,ar=f.result_and_audit(i)
        r['ancestry_completed_steps']=6000
        with self.assertRaises(s.ContractError):s.validate_worker_receipt(i,r)
        i['start_step']=False
        with self.assertRaises(s.ContractError):s.validate_intent(i)

    def test_portable_POSIX_output_and_source_only_CLI(self):
        f=self.fixture();remote=copy.deepcopy(f.contract);remote['runtime_output_root']='/home/synthetic/outputs'
        intent=AdaptationController(remote).plan_next_intents()[0]
        self.assertTrue(intent['output_dir'].startswith('/home/synthetic/outputs/'))
        self.assertNotIn('\\',intent['output_dir'])
        contract_ref=write(f.root/'CONTRACT.json',f.contract);state=f.root/'CONTROLLER_STATE.json'
        def cli(source,*argv):
            done=subprocess.run([sys.executable,'-X','utf8','-B',str(BASE/source),*map(str,argv)],
                capture_output=True,text=True,encoding='utf-8',check=False)
            self.assertEqual(done.returncode,0,done.stderr)
        cli('adaptation_controller.py','--contract',contract_ref['path'],'--state',state,'--operation','initialize')
        f.finish();write(state,f.controller.snapshot())
        refs=write(f.root/'REFERENCES.json',f.references);score=f.root/'CLI_SCORE.json'
        cli('local_scorer.py','--contract',contract_ref['path'],'--state',state,'--references',refs['path'],
            '--metric-bindings',f.bindings_ref['path'],'--metric-bindings-sha256',f.bindings_ref['sha256'],
            '--workspace',f.root,'--output',score)
        cli('adaptation_controller.py','--contract',contract_ref['path'],'--state',state,'--operation','accept-score',
            '--artifact',score,'--artifact-sha256',s.file_sha(score))
        cli('adaptation_controller.py','--contract',contract_ref['path'],'--state',state,'--operation','decide',
            '--decision','candidate_for_independent_confirmation')
        self.assertEqual(s.read_json(state)['state']['decision'],'candidate_for_independent_confirmation')

    def test_nonself_model_views_are_exactly_bound_not_opaque(self):
        f=self.fixture();b=f.contract['study_binding'];scope=s.SCOPES[0];arm=s.ARMS[0]
        projection=s.model_training_projection(f.contract)
        common={'proposal_sha256':s.PROPOSAL_SHA,'core_source_sha256':b['model_bundle_sha256']}
        viewcommon=dict(common,worker_source_bundle_sha256=b['source_bundle_sha256'],
            worker_freeze={'path':str(f.root/'NO_ACTUAL_FREEZE.json'),'sha256':b['freeze_sha256']},
            whole_source_freeze_sha256=b['freeze_sha256'],training_projection_sha256=s.digest(projection),
            kind='scientific_adaptation',target_updates=6000,authority_created=False,
            new_training_updates=0,passed_CPU_or_CUDA_gate_created=False)
        frozen=dict(viewcommon,schema='supervised_adaptation_source_freeze_v1',
            source_hashes={n:r['sha256'] for n,r in f.contract['source_files'].items()},
            old_root_closure_sha256=s.OLD_CLOSURE_SHA,old_source_freeze_sha256=s.OLD_FREEZE_SHA)
        study=dict(viewcommon,schema='supervised_adaptation_study_contract_v1',scopes=projection['scopes'],
            seeds=f.contract['seeds'],arms=list(s.ARMS),stage=s.STAGE,inherited_SSL_steps=6000,
            inherited_head_steps=6000,checkpoint_points=list(s.POINTS))
        refs={'freeze':write(f.root/'NONSELF_MODEL_FREEZE_VIEW.json',frozen),
              'study_contract':write(f.root/'NONSELF_MODEL_STUDY_VIEW.json',study)}
        for name in ('CPU_gate','CUDA_gate'):
            refs[name]=write(f.root/(name+'.json'),dict(common,
                schema='supervised_adaptation_'+name.replace('_gate','')+'_engineering_gate_v1',
                simulation_only=True,passed=True))
        root=dict(common,schema='supervised_adaptation_root_admission_v1',status='ADMITTED',simulation_only=True,
            kind='scientific_adaptation',target_updates=6000,study_binding=b,scopes=list(s.SCOPES),arms=list(s.ARMS),
            permitted_devices=['cuda:0'],bound_refs={n:r['sha256'] for n,r in refs.items()})
        live=write(f.root/'SYNTHETIC_MODEL_ROOT.json',root);refs['root_admission']=live
        admission={'schema':'supervised_adaptation_admission_v1','kind':'scientific_adaptation',
            'proposal_sha256':s.PROPOSAL_SHA,'core_source_sha256':b['model_bundle_sha256'],
            'scope':scope,'arm':arm,'target_updates':6000,'refs':refs}
        s.validate_engine_admission(admission,scope,arm,b,live,True,projection)
        # Updating opaque refs and root hashes cannot legitimize a stale WholeFREEZE.
        frozen['whole_source_freeze_sha256']=s.digest('different_freeze')
        refs['freeze']=write(f.root/'WRONG_MODEL_FREEZE_VIEW.json',frozen)
        root['bound_refs']={n:r['sha256'] for n,r in refs.items() if n!='root_admission'}
        live=write(f.root/'SYNTHETIC_WRONG_ROOT.json',root);refs['root_admission']=live
        with self.assertRaises(s.ContractError):s.validate_engine_admission(admission,scope,arm,b,live,True,projection)
        frozen['whole_source_freeze_sha256']=b['freeze_sha256'];refs['freeze']=write(f.root/'RESTORED_MODEL_FREEZE_VIEW.json',frozen)
        study['scopes']=copy.deepcopy(projection['scopes'])
        study['scopes'][scope]['parents'][s.PARENT_ARMS[0]]['checkpoint_sha256']=s.digest('different_parent')
        refs['study_contract']=write(f.root/'WRONG_MODEL_STUDY_VIEW.json',study)
        root['bound_refs']={n:r['sha256'] for n,r in refs.items() if n!='root_admission'}
        live=write(f.root/'SYNTHETIC_WRONG_PARENT_ROOT.json',root);refs['root_admission']=live
        with self.assertRaises(s.ContractError):s.validate_engine_admission(admission,scope,arm,b,live,True,projection)

    def test_audit_reusing_training_process_identity_rejected(self):
        f=self.fixture(cap=1);i=f.controller.plan_next_intents()[0];r,rr,a,ar=f.result_and_audit(i)
        a['identity']=copy.deepcopy(r['identity'])
        with self.assertRaises(s.ContractError):s.validate_saved_audit(i,r,rr['sha256'],a)


if __name__=='__main__':
    RUN.mkdir(parents=True,exist_ok=False)
    focused='--focused-final-guards' in sys.argv
    selected=['test_nonself_model_views_are_exactly_bound_not_opaque',
              'test_audit_reusing_training_process_identity_rejected'] if focused else None
    suite=unittest.TestSuite(ContractTests(name) for name in selected) if focused else unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    receipt={'schema':'warm_adaptation_synthetic_controller_gate_v1','simulation_only':True,
        'passed':result.wasSuccessful(),'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'real_model_constructions':0,'real_optimizer_updates':0,'real_backward_calls':0,'real_query_truth_loads':0,
        'fake_scientific_counts_are_only_synthetic_message_fields':True,
        'SSH_calls':0,'GPU_contexts':0,'actual_launches':0,'new_scientific_freeze_created':False,
        'worker_audit_model_integration_checked':False,
        'focused_final_guard_amendment':focused,
        'prior_16_check_receipt':{'path':str(BASE/'synthetic_checks_bdd0650a769449bf8fe909ea4f0b6dc7'/'RECEIPT.json'),
            'sha256':'cde4d56d0649023f1c6cc9839461d451727e55954edca4e90c60caa83494dc9b'} if focused else None,
        'source_hashes':{n:s.file_sha(BASE/n) for n in ('control_schema.py','adaptation_controller.py','local_scorer.py','check_controller_contract.py')},
        'fixture_root':str(RUN),'failure_details':[{'test':str(t),'traceback':trace} for t,trace in result.failures+result.errors]}
    ref=write(RUN/'RECEIPT.json',receipt)
    print(json.dumps(ref,ensure_ascii=False))
    sys.exit(0 if result.wasSuccessful() else 1)
