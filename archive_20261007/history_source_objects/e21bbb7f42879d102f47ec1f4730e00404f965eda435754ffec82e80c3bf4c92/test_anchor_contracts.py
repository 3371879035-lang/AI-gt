"""Only the prospective FIT-anchor boundary delta; no original 33-suite rerun."""
import copy,importlib.util,io,json,pathlib,sys,unittest
H=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('anchor_fixture_helpers',H/'test_pipeline.py')
helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers)
p=helpers.p;LOADED_SHA=p.sha(H/'pipeline.py');TEST_SHA=p.sha(__file__)
BEFORE=set(sys.modules);CASES=[]

class Fixture(helpers.Fixture):
    def __init__(self):
        super().__init__();CASES.append(str(self.root))
        query=self.c['deployed_source_graph'];self.c['exact_control_source_graph']=copy.deepcopy(query)
        member=query['members'][0]
        self.c['training_source_graph']=dict(schema='training_graph_with_declared_fit_anchors_v1',query_function_graph=copy.deepcopy(query),fit_anchor_by_arm={arm:dict(use_kind=kind,source_ref=member['source_ref'],recipe_ref=self.json(arm+'_anchor_recipe.json',dict(scope='SYNTHETIC',training_base=kind)),calibration_recipe_ref=member['calibration_recipe_ref']) for arm,kind in [('control','row_excluded_oof'),('child','supervised_self_fit_anchor')]})
    def audit(self,name,kind='supervised_self_fit_anchor',rows=None,predicted=None,ancestor_leak=None,native_context=False):
        rows=self.ids[:10] if rows is None else rows;predicted=rows if predicted is None else predicted
        fit=self.json(name+'/fit.json',rows);prediction=self.json(name+'/prediction.json',predicted)
        detail=dict(fit_idx=rows,detail=dict(preprocessing=dict(fit_idx=rows),selection=dict(inner_train_global_idx=rows[:6],inner_stop_global_idx=rows[6:]),calibration=dict(calibration_fit_idx=rows)))
        if ancestor_leak is not None:detail['detail']['calibration']['calibration_fit_idx']=[ancestor_leak]
        trace=self.json(name+'/actual_trace.json',dict(fit_trace=[detail]))
        context_data=self.c['data_ref']['sha256'];units=self.c['units']
        if native_context:
            context_data=p.canonical(dict(scope='SYNTHETIC_SOURCE_DATASET_FINGERPRINT'))
            context=self.json(name+'/capsule_record.json',dict(data_hash=context_data));self.c['input_bindings'][context['path']]=context['sha256']
            units=dict(Iron='ton',Time='minute');self.c['teacher_audit_context']=dict(units=units,data_identity_ref=context,data_identity_pointer=['data_hash'])
        return self.json(name+'/audit.json',dict(use_kind=kind,fit_rows=fit,prediction_rows=prediction,data_sha256=context_data,units=units,fit_scope='current_nested_fold',global_oof_resplit=False,ancestor_trace_ref=trace,ancestor_trace_pointer=['fit_trace',0],self_label_paths_declared=kind=='supervised_self_fit_anchor',usage_domain='supervised_fit_loss_anchor',honest_oof_risk=False))
    def actual_graph(self,arm):
        rows=self.ids[:10];model=self.bytes(arm+'/MODEL.mock',b'SYNTHETIC_OPAQUE_MODEL_NO_RESTORE')
        graph=super().graph(arm,rows,model,arm);body=self.pipe.read(graph)
        audit=self.audit(arm+'/anchor',kind='row_excluded_oof',rows=rows[:-1],predicted=rows[-1:]) if arm=='control' else self.audit(arm+'/anchor')
        body.update(training_anchor_declaration=self.c['training_source_graph']['fit_anchor_by_arm'][arm],serving_reads_training_anchor=False,teacher_fit_audits=[audit])
        return self.refresh(graph,body)

class AnchorContracts(unittest.TestCase):
    def test_supervised_full_fit_self_label_paths_are_legal_and_honest(self):
        f=Fixture();audit=f.audit('fullfit');value=f.pipe.teacher_audit(f.c,audit,set(f.ids[:10]),set(f.ids[10:25]))
        self.assertEqual(value['use_kind'],'supervised_self_fit_anchor');self.assertFalse(value['honest_oof_risk'])
    def test_native_actual_trace_units_and_dataset_fingerprint_are_explicitly_bound(self):
        f=Fixture();audit=f.audit('native',native_context=True)
        value=f.pipe.teacher_audit(f.c,audit,set(f.ids[:10]),set(f.ids[10:25]))
        self.assertEqual(value['units'],dict(Iron='ton',Time='minute'));self.assertNotEqual(value['data_sha256'],f.c['data_ref']['sha256'])
    def test_actual_replay_embedded_audit_is_hash_bound_without_fabricating_an_audit_file(self):
        f=Fixture();audit=f.audit('native_embedded',native_context=True);replay=f.json('native_embedded/REPLAY.json',dict(teacher_fit_audits=[f.pipe.read(audit)],scope='SYNTHETIC_PROTOCOL_ONLY'))
        value=f.pipe.teacher_audit(f.c,dict(ref=replay,pointer=['teacher_fit_audits',0]),set(f.ids[:10]),set(f.ids[10:25]))
        self.assertEqual(value['use_kind'],'supervised_self_fit_anchor')
    def test_ownrefit_self_fit_excludes_va(self):
        f=Fixture();rows=f.ids[:14];audit=f.audit('ownrefit',rows=rows)
        f.pipe.teacher_audit(f.c,audit,set(rows),set(f.ids[20:25]))
        bad=f.audit('ownrefit_bad',rows=rows,predicted=[f.ids[20]])
        with self.assertRaises(p.Rejected):f.pipe.teacher_audit(f.c,bad,set(rows),set(f.ids[20:25]))
    def test_self_fit_cannot_consume_inner_eval_prediction_or_labels(self):
        f=Fixture();audit=f.audit('B_query',predicted=[f.ids[10]])
        with self.assertRaises(p.Rejected):f.pipe.teacher_audit(f.c,audit,set(f.ids[:10]),set(f.ids[10:25]))
        bad=f.audit('B_fit',rows=[*f.ids[:10],f.ids[10]])
        with self.assertRaises(p.Rejected):f.pipe.teacher_audit(f.c,bad,set(f.ids[:10]),set(f.ids[10:25]))
    def test_self_fit_calibration_ancestor_cannot_touch_outer_rows(self):
        f=Fixture();audit=f.audit('ancestor',ancestor_leak=f.ids[20])
        with self.assertRaises(p.Rejected):f.pipe.teacher_audit(f.c,audit,set(f.ids[:10]),set(f.ids[10:25]))
    def test_oof_ancestors_must_exclude_their_prediction_rows(self):
        f=Fixture();audit=f.audit('oof',kind='row_excluded_oof',rows=f.ids[:9],predicted=f.ids[9:10],ancestor_leak=f.ids[9])
        with self.assertRaises(p.Rejected):f.pipe.teacher_audit(f.c,audit,set(f.ids[:10]),set(f.ids[10:25]))
    def test_boolean_ancestry_claim_cannot_replace_real_bound_trace(self):
        f=Fixture();audit=f.audit('claims');body=f.pipe.read(audit);body.pop('ancestor_trace_ref');body.pop('ancestor_trace_pointer');body['ancestor_label_rows_within_fit']=True
        with self.assertRaises((p.Rejected,KeyError)):f.pipe.teacher_audit(f.c,f.refresh(audit,body),set(f.ids[:10]),set(f.ids[10:25]))
    def test_declared_different_train_anchors_share_exact_query_graph(self):
        f=Fixture();f.init()
        for arm in ('control','child'):f.pipe.graph(f.c,f.actual_graph(arm),set(f.ids[:10]),set(f.ids[10:25]),arm)
        self.assertEqual(f.state()['state'],'SOURCE_READY');self.assertEqual(f.state()['actual_counts']['fits'],0)
    def test_query_function_or_coefficient_drift_is_rejected_before_init(self):
        f=Fixture();f.c['training_source_graph']['query_function_graph']['members'][0]['coefficient']=.427
        with self.assertRaises(p.Rejected):f.init()
    def test_serving_cannot_read_training_oof_or_self_fit_anchor(self):
        f=Fixture();graph=f.actual_graph('child');body=f.pipe.read(graph);body['serving_reads_training_anchor']=True
        with self.assertRaises(p.Rejected):f.pipe.graph(f.c,f.refresh(graph,body),set(f.ids[:10]),set(f.ids[10:25]),'child')
    def test_actual_training_anchor_cannot_be_silently_swapped(self):
        f=Fixture();graph=f.actual_graph('child');body=f.pipe.read(graph);body['training_anchor_declaration']=f.c['training_source_graph']['fit_anchor_by_arm']['control']
        with self.assertRaises(p.Rejected):f.pipe.graph(f.c,f.refresh(graph,body),set(f.ids[:10]),set(f.ids[10:25]),'child')
    def test_existing_strict_row_excluded_graph_contract_remains_legal(self):
        f=helpers.Fixture();CASES.append(str(f.root));graph=f.graph('legacy',f.ids[:10],f.bytes('legacy/model.mock',b'SYNTHETIC'),'child')
        f.pipe.graph(f.c,graph,set(f.ids[:10]),set(f.ids[10:25]),'child')

if __name__=='__main__':
    stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(AnchorContracts))
    report=dict(status='PROSPECTIVE_ANCHOR_DELTA_CONTRACTS_PASS' if result.wasSuccessful() else 'FAILED',test_count=result.testsRun,failures=len(result.failures),errors=len(result.errors),output=stream.getvalue(),pipeline_sha256=LOADED_SHA,tests_sha256=TEST_SHA,fixture_helper_sha256=p.sha(H/'test_pipeline.py'),baseline_33_suite_rerun=False,baseline_33_source_sha256='cea0550eff6cafd6b418a25523598e9fd0aa9f6d513f3235995ecebd83289443',numeric_imports=sorted({'numpy','torch','pandas'}&(set(sys.modules)-BEFORE)),actual_fit_calls=0,official_arrays_decoded=0,model_loads=0,production_configuration_initialized=False,production_admitted=False,fixture_roots=CASES)
    p.store(H/'ANCHOR_CONTRACT_TEST_RESULTS.json',report);print(json.dumps(report,ensure_ascii=False));sys.exit(0 if result.wasSuccessful() else 1)
