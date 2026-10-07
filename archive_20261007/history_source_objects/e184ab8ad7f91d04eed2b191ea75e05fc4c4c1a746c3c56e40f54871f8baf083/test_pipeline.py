"""Adversarial protocol tests with isolated mock evidence, never actual fits."""
import copy, importlib.util, io, json, pathlib, sys, unittest, uuid, zipfile
from datetime import datetime,timezone,timedelta
H=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('release_pipeline_under_test',H/'pipeline.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
PIPELINE_LOADED_SHA=p.sha(H/'pipeline.py');TEST_LOADED_SHA=p.sha(__file__)
BEFORE_NUMERIC=set(sys.modules)
CASES=[]

class Fixture:
    def __init__(self):
        self.root=H/'test_evidence'/uuid.uuid4().hex;self.root.mkdir(parents=True)
        p.store(self.root/'SETTINGS.json',dict(total_cpu_cap=20,native_threads_per_worker=1,preimport_min_gib=5.9,runtime_reserve_gib=5.,default_unknown_worker_gib=1.4))
        self.time=datetime.now(timezone.utc)+timedelta(hours=1)
        self.pipe=p.Pipeline(self.root/'state',root=self.root,clock=lambda:self.time)
        self.ref=lambda path:dict(path=str(path.relative_to(self.root)),sha256=p.sha(path))
        self.serial=0;self.ids=[f'TRAIN_{i:06d}' for i in range(2754)]
        self.extra=0;self.zero_control=False
        self.testids=[f'R2S2_TEST_FIXTURE_{i:06d}' for i in range(322)]
        source=self.bytes('source.py',b'synthetic source protocol fixture, no implementation or trained model')
        wrapper=self.bytes('wrapper.py',b'synthetic lazy wrapper fixture')
        helper=self.bytes('helper.py',b'synthetic finite helper fixture')
        data=self.bytes('dataset.bin',b'no real data; artificial opaque hash identity')
        parent=self.json('parent_recipe.json',dict(recipe='fixed_parent'))
        control=self.json('control_recipe.json',dict(recipe='fixed_exact_control'))
        child=self.json('child_recipe.json',dict(recipe='fixed_child'))
        calibration=self.json('calibration_recipe.json',dict(recipe='identity_no_calibration'))
        graph=lambda recipe:dict(uses_teacher_or_meta=True,uses_combiner=False,members=[dict(member_id='main',source_ref=source,recipe_ref=recipe,calibration_recipe_ref=calibration)])
        ready=self.json('source_ready.json',dict(status='SOURCE_READY_ZERO_ACTUAL',actual_fit_calls=0,source_sha256=source['sha256'],wrapper_sha256=wrapper['sha256']))
        allrows=self.json('training_rows.json',self.ids);tests=self.json('test_ids.json',self.testids)
        self.support={}
        for fold,shift in [('dev0',0),('dev1',2)]:
            a=self.json(f'{fold}/innerfit.json',self.ids[shift:shift+10]);b=self.json(f'{fold}/innereval.json',self.ids[shift+10:shift+14])
            tr=self.json(f'{fold}/ownrefit.json',self.ids[shift:shift+14]);va=self.json(f'{fold}/outereval.json',self.ids[shift+20:shift+25])
            self.support[fold]=self.json(f'{fold}/support.json',dict(fold=fold,data_sha256=data['sha256'],training_rows_sha256=allrows['sha256'],units=dict(tap_iron='TON',tap_time_len='MIN'),inner_fit_rows=a,inner_eval_rows=b,ownrefit_rows=tr,outer_eval_rows=va))
        self.c=dict(schema='release_configuration_v1',experiment_id='MOCK_ONLY',recipe_id='MOCK_FIXED',dataset_version='synthetic_round2_v2',timezone='Asia/Shanghai',deadline_asia_shanghai=(self.time+timedelta(minutes=30)).astimezone(p.TZ).isoformat(),deadline_authority='explicit_user_deadline',
          folds=['dev0','dev1'],fold_evidence_kind='reused_development_not_pristine',automatic_fit_retry=False,official_feedback_used_for_fit=False,
          recipe=dict(mechanism_id='MOCK_ONLY_STRUCTURE',structure=dict(method='mock_residual'),seed=77,learning_rate=.001,epochs=1),minimum_gain=0.,
          counter_fields=dict(supervised_updates='optimizer_updates',weight_updates=None,primary_vjps='training_primary_VJPs',weight_vjps=None,extra_vjps='extra_diagnostic_VJPs'),maximum_total_counts=dict(fits=9,supervised_updates=9,weight_updates=0,training_vjps=9,extra_vjps=0),
          resource_contract=dict(native_threads=1,interop_threads=1,preimport_gib=5.9,runtime_reserve_gib=5.,total_core_cap=20,unknown_worker_gib=1.4),
          source_bindings={r['path']:r['sha256'] for r in [source,wrapper,helper]},input_bindings={data['path']:data['sha256']},source_ready_ref=ready,numeric_source_sha256=source['sha256'],wrapper_sha256=wrapper['sha256'],helper_sha256=helper['sha256'],test_ids_ref=tests,
          parent_recipe_sha256=parent['sha256'],control_recipe_sha256=control['sha256'],fold_support_refs=self.support,metric_name='Time_MAE_MIN',
          units=dict(tap_iron='TON',tap_time_len='MIN'),data_ref=data,training_rows_ref=allrows,parent_recipe_ref=parent,control_recipe_ref=control,calibration_recipe_ref=calibration,
          training_source_graph=graph(child),deployed_source_graph=graph(child),exact_control_source_graph=graph(control),scope='SYNTHETIC_MOCK_CONTRACT_ONLY')
        self.c['expected_fixed_calls']=[dict(arm=arm,stage=stage,actual_fit_calls=1) for arm in ('control','child') for stage in ('selection','refit')]
        self.c['state_names_by_arm']={arm:dict(selection=['selected'],refit=['refit']) for arm in ('control','child')}
        self.c['expected_workers']=[dict(worker_id=arm,actual_fit_calls=2) for arm in ('control','child')]
        self.c['required_deployment_fit_calls']=1
        self.c['runtime_interface']=dict(format='torch_stage_v1')
        self.c['scientific_identity']=dict(effective_structure=self.c['recipe']['structure'],representation='fixture_X_only',supervision='fixture_Time_TON_MIN',starting_point='fixture_same_frozen_parent')
    def bytes(self,name,value):
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(value);return self.ref(path)
    def json(self,name,value):
        path=self.root/name;p.store(path,value);return self.ref(path)
    def refresh(self,ref,value):return self.json(ref['path'],value)
    def init(self):return self.pipe.initialize(self.c)
    def state(self):return p.json_read(self.pipe.state_path(self.c['experiment_id']))
    def envelope(self,stage,**extra):
        s=self.state();return dict(kind=stage,experiment_id=self.c['experiment_id'],recipe_sha256=s['recipe_sha256'],configuration_sha256=s['configuration_sha256'],source_bindings=self.c['source_bindings'],**extra)
    def advance(self,stage,item):
        self.serial+=1;ref=self.json(f'receipt_{self.serial}.json',item);self.time+=timedelta(seconds=2);return self.pipe.advance(self.c['experiment_id'],stage,ref)
    def reviewed_admitted(self):
        self.init()
        reviews=[self.json(f'review_{i}.json',dict(status='MOCK_APPROVED',scope='SYNTHETIC_ONLY')) for i in range(3)]
        self.advance('REVIEWED',self.envelope('REVIEWED',source_approved=True,runtime_approved=True,root_read_source_and_peer=True,source_peer_review=reviews[0],runtime_peer_review=reviews[1],root_review=reviews[2]))
        resources=self.json('resources.json',dict(free_gib=8.,outstanding_reserved_gib=0.,logical_cores=22,busy_cores=1.,pending_native_workers=0,observed_utc=self.time.isoformat()))
        self.advance('ADMITTED',self.envelope('ADMITTED',resource_observation=resources,maximum_total_counts=self.c['maximum_total_counts'],root_authorized_finite_fit=True,automatic_fit_retry=False))
    def identity(self,pid,cold=False):
        cmd=['fixture-python','--cold','attempt_'+str(pid)] if cold else ['fixture-python','--fit-arm','fixture']
        return dict(pid=pid,create_time=self.time.timestamp()+1.,executable='fixture-python',cmdline=cmd,source_sha256=self.c['wrapper_sha256'],helper_sha256=self.c['helper_sha256'])
    def graph(self,name,rows,model,role,leak=False,resplit=False):
        expected=self.c['exact_control_source_graph'] if role=='control' else self.c['deployed_source_graph'];m=expected['members'][0]
        fit=self.json(name+'/teacher_fit_rows.json',rows[:-1]);predict=self.json(name+'/teacher_prediction_rows.json',rows[-1:])
        if leak:fit=self.json(name+'/teacher_fit_rows.json',[*rows[:-1],self.ids[10]])
        ancestry=[dict(role=role,fit_rows=fit,source_ref=m['source_ref'],recipe_ref=m['recipe_ref'],fitted=True) for role in ('teacher','preprocessing','internal_selection','calibration')]
        audit=self.json(name+'/teacher_audit.json',dict(use_kind='row_excluded_oof',data_sha256=self.c['data_ref']['sha256'],units=self.c['units'],fit_rows=fit,prediction_rows=predict,global_oof_resplit=False,fit_scope='current_nested_fold',ancestor_fit_audits=ancestry))
        rowref=self.json(name+'/graph_rows.json',rows);cal=self.json(name+'/calibration_parameters.json',dict(scale=1.,offset=0.))
        return self.json(name+'/graph.json',dict(schema='training_serving_graph_v1',source_graph=expected,data_sha256=self.c['data_ref']['sha256'],units=self.c['units'],parent_recipe_sha256=self.c['parent_recipe_sha256'],training_rows=rowref,global_oof_resplit=resplit,combiner_oof_scope='nested_current_fold' if expected['uses_combiner'] else 'not_used',uses_teacher_or_meta=expected['uses_teacher_or_meta'],members=[dict(**m,model_ref=model,calibration_parameters_ref=cal,training_rows=rowref,units=self.c['units'])],teacher_fit_audits=[audit] if expected['uses_teacher_or_meta'] else []))
    def cold(self,name,model,inputref,expected,pid):
        identity=self.identity(pid,True);output=self.bytes(name+'/FRESH.npy',self.pipe.ref(expected).read_bytes())
        launch=self.json(name+'/LAUNCH.json',identity);start=self.json(name+'/START.json',identity)
        receipt=self.json(name+'/RECEIPT.json',dict(identity=identity,target_free=True,new_fit_calls=0,attempt_id='attempt_'+str(pid),model_sha256=model['sha256'],input_sha256=inputref['sha256'],output_sha256=output['sha256']))
        return dict(receipt=receipt,launch=launch,start=start,model=model,input=inputref,output=output,expected=expected,same_order_fresh_cold_exact=True)
    def fold(self,fold,parent=5.,control=4.8,child=4.6,leak=False,resplit=False):
        stages=[];cold=[];workers=[];pid=100 if fold=='dev0' else 200
        support=p.json_read(self.pipe.ref(self.support[fold]));partitions={k:p.json_read(self.pipe.ref(support[v])) for k,v in [('selection','inner_fit_rows'),('refit','ownrefit_rows')]}
        for arm in ('control','child'):
            start=self.json(f'{fold}/{arm}/START.json',self.identity(pid));launch=self.json(f'{fold}/{arm}/LAUNCH.json',self.identity(pid))
            armfits=next(v['actual_fit_calls'] for v in self.c['expected_workers'] if v['worker_id']==arm)
            complete=self.json(f'{fold}/{arm}/FIT_COMPLETE.json',dict(actual_fit_calls=armfits,outer_labels_decoded=False));workers.append(dict(worker_id=arm,start=start,launch=launch,complete=complete,exit_proven=True));pid+=1
            for stage in ('selection','refit'):
                name=f'{fold}/{arm}/{stage}';names=self.c['state_names_by_arm'][arm][stage];files={};models=[]
                actualfits=next(v['actual_fit_calls'] for v in self.c['expected_fixed_calls'] if v['arm']==arm and v['stage']==stage)
                diag=self.json(name+'/'+stage+'_DIAGNOSTICS.json',dict(fit_rows=len(partitions[stage]),optimizer_updates=actualfits,training_primary_VJPs=actualfits,extra_diagnostic_VJPs=self.extra));files[pathlib.Path(diag['path']).name]=diag['sha256']
                for suffix in ('_CURVES.json','_SETTINGS.json'):
                    ref=self.json(name+'/'+stage+suffix,dict(scope='SYNTHETIC'));files[pathlib.Path(ref['path']).name]=ref['sha256']
                for label in names:
                    model=self.bytes(name+'/'+label+'.pt',('MOCK_MODEL '+name+label).encode());models.append(model)
                    inp=self.bytes(name+'/'+label+'_INPUT.npz',b'MOCK_TARGET_FREE_X_PARENT');exp=self.bytes(name+'/'+label+'_EXPECTED.npy',('MOCK_EXPECTED '+name+label).encode())
                    for ref in (model,inp,exp):files[pathlib.Path(ref['path']).name]=ref['sha256']
                    cold.append(self.cold(name+'/'+label+'_cold',model,inp,exp,pid));pid+=1
                persisted=self.json(name+'/'+stage+'_PERSISTED.json',dict(status='SUCCESSFUL_STAGE_PERSISTED',stage=stage,file_sha256=files))
                graph=self.graph(name,partitions[stage],models[0],arm,leak=leak and stage=='selection',resplit=resplit)
                stages.append(dict(arm=arm,stage=stage,actual_fit_calls=actualfits,persisted=persisted,diagnostics=diag,training_graph=graph))
        metrics=self.json(f'{fold}/actual_metrics.json',dict(parent=parent,control=control,child=child,scope='SYNTHETIC_ONLY'))
        return self.envelope('FIT_COMPLETE',fold=fold,same_fold_parent_recipe_sha256=self.c['parent_recipe_sha256'],exact_control_recipe_sha256=self.c['control_recipe_sha256'],support_ref=self.support[fold],outer_labels_decoded=False,official_feedback_used_for_fit=False,external_data_or_weights_used=False,fit_workers=workers,stages=stages,cold_states=cold,metric_evidence=dict(ref=metrics,pointers={k:[k] for k in ('parent','control','child')}),metric_name=self.c['metric_name'],metric_scope='reused_fold_local_not_official')
    def qualify(self):
        s=self.state();review=self.json('transfer_review.json',dict(status='MOCK_APPROVED'))
        return self.advance('TRANSFER_QUALIFIED',self.envelope('TRANSFER_QUALIFIED',fold_receipts={k:v['receipt'] for k,v in s['folds'].items()},fixed_recipe_replication=True,root_reviewed_actual_evidence=True,new_seed_lr_or_clock_search=False,independent_transfer_review=review))
    def through_qualified(self):
        self.reviewed_admitted()
        for fold in self.c['folds']:self.advance('FIT_COMPLETE',self.fold(fold))
        self.qualify()
    def package(self,old_ids=False,serving_drift=False):
        s=self.state();model=self.bytes('deployment/model.pt',b'MOCK_FULL_DEPLOYMENT');inp=self.bytes('deployment/INPUT.npz',b'MOCK_TARGETFREE_TEST_X');exp=self.bytes('deployment/EXPECTED.npy',b'MOCK_PREDICTIONS')
        diagnostic=self.json('deployment/diagnostics.json',dict(fit_rows=2754,optimizer_updates=1,training_primary_VJPs=1,extra_diagnostic_VJPs=self.extra))
        graph=self.graph('deployment',self.ids,model,'child');serving=graph
        if serving_drift:
            value=p.json_read(self.pipe.ref(graph));value['members'][0]['calibration_parameters_ref']=self.json('deployment/wrong_calibration.json',dict(scale=2.,offset=0.));serving=self.json('deployment/serving_graph.json',value)
        ids=['OLD_VERSION_'+str(i) for i in range(322)] if old_ids else self.testids
        data=('sample_id,pred_tap_iron,pred_tap_time_len\n'+''.join(i+',500,100\n' for i in ids)).encode()
        buff=io.BytesIO()
        with zipfile.ZipFile(buff,'w') as z:z.writestr('result.csv',data)
        archive=self.bytes('deployment/MOCK_ONLY_RESULT.zip',buff.getvalue())
        return self.envelope('PACKAGE_VERIFIED',dataset_version='synthetic_round2_v2',source_recipe_sha256=s['recipe_sha256'],zip=archive,csv_sha256=__import__('hashlib').sha256(data).hexdigest(),serving_graph=serving,
          deployment=dict(actual_fit_calls=1,recipe_sha256=s['recipe_sha256'],fit_after_transfer_qualification=True,diagnostics=diagnostic,model=model,training_graph=graph,cold=self.cold('deployment/cold',model,inp,exp,900),outer_or_test_labels_decoded=False,official_feedback_used_for_fit=False))

class GraphFixture(Fixture):
    """Actual graph's JSON receipt interface; artifact bytes remain artificial."""
    def __init__(self):
        super().__init__()
        fit=self.bytes('fit_worker.py',b'MOCK positional fit entrypoint');cold=self.bytes('cold_worker.py',b'MOCK positional cold entrypoint')
        science=next(m['source_ref'] for m in self.c['deployed_source_graph']['members'])
        self.c['source_bindings'].update({v['path']:v['sha256'] for v in (fit,cold)})
        self.c['source_ready_ref']=self.json('source_ready.json',dict(status='SOURCE_READY_STDLIB',actual_fit_calls=0,science_sha256=science['sha256']))
        self.c['runtime_interface']=dict(format='graph_json_v1',science_ref=science,fit_worker_ref=fit,cold_worker_ref=cold,fit_script_argv_index=4,cold_script_argv_index=4,cold_attempt_argv_index=7,
          state_arm_argv_index=5,state_stage_argv_index=6,source_arm_names=dict(control='control',child='child'),source_stage_names=dict(selection='selection',refit='refit'),row_identity_encoding='identity_string',
          persistence=dict(status='MODEL_INPUT_EXPECTED_CURVES_SAVED_BEFORE_COLD',files_key='files',diagnostics_are_persisted_receipt=True,model_filename='MODEL.json',state_files=['MODEL.json','INPUT.npz','EXPECTED.npy','CURVES.json','SETTINGS.json']))
        self.c['expected_workers']=[dict(worker_id=a+'/'+s,actual_fit_calls=1) for a in ('control','child') for s in ('selection','refit')]
        for name in ('training_source_graph','deployed_source_graph','exact_control_source_graph'):self.c[name]['uses_teacher_or_meta']=False
        self.c['counter_fields']=dict(supervised_updates='optimizer_updates',weight_updates=None,primary_vjps='vjp_calls',weight_vjps=None,extra_vjps=None)
        self.c['additional_counter_fields']=dict(sparse_solves='sparse_solves')
        self.c['maximum_total_counts']=dict(fits=9,supervised_updates=0,weight_updates=0,training_vjps=0,extra_vjps=0,sparse_solves=5)
        self.c['deadline_asia_shanghai']=None;self.c['deadline_authority']='notimedwindow'
    def native_identity(self,pid,role,arm,stage,attempt=None):
        interface=self.c['runtime_interface'];worker=interface[role+'_worker_ref'];script=str(self.pipe.ref(worker))
        cmd=['fixture-python','-X','utf8','-B',script,arm,stage]
        if attempt is not None:cmd.append(attempt)
        cmd+=['--reservation-token','MOCK_NONCE_'+str(pid)]
        return dict(pid=pid,create_time=self.time.timestamp()+1.,executable='fixture-python',cmdline=cmd,source_sha256=interface['science_ref']['sha256'],helper_sha256=worker['sha256'])
    def fold(self,fold,parent=5.,control=4.8,child=4.6):
        stages=[];colds=[];workers=[];pid=1000 if fold=='dev0' else 2000
        support=p.json_read(self.pipe.ref(self.support[fold]));rows={s:p.json_read(self.pipe.ref(support[r])) for s,r in [('selection','inner_fit_rows'),('refit','ownrefit_rows')]}
        for arm in ('control','child'):
            for stage in ('selection','refit'):
                name=f'{fold}/{arm}/{stage}';identity=self.native_identity(pid,'fit',arm,stage);pid+=1
                start=self.json(name+'/START.json',identity);launch=self.json(name+'/LAUNCH.json',{k:identity[k] for k in ('pid','create_time','executable','cmdline')})
                model=self.json(name+'/MODEL.json',dict(scope='SYNTHETIC_PROTOCOL_BYTES',arm=arm,stage=stage))
                inp=self.bytes(name+'/INPUT.npz',b'SYNTHETIC_OPAQUE_TARGETFREE_INPUT');exp=self.bytes(name+'/EXPECTED.npy',('MOCK_EXPECTED '+name).encode())
                curves=self.json(name+'/CURVES.json',dict(kind='ONE_TERMINAL_FIT_NO_EPOCH_SELECTION',query_metrics_absent=True))
                settings=self.json(name+'/SETTINGS.json',dict(arm=arm,stage=stage))
                query=p.json_read(self.pipe.ref(support['inner_eval_rows'] if stage=='selection' else support['outer_eval_rows']))
                persisted=self.json(name+'/PERSISTED.json',dict(status='MODEL_INPUT_EXPECTED_CURVES_SAVED_BEFORE_COLD',files={pathlib.Path(v['path']).name:v['sha256'] for v in (model,inp,exp,curves,settings)},actual_fit_calls=1,sparse_solves=1 if arm=='child' else 0,epochs=0,optimizer_updates=0,vjp_calls=0,science_sha256=self.c['runtime_interface']['science_ref']['sha256'],query_truth_decoded=0,identity=identity,stage_boundary=dict(fit_ids=rows[stage],query_ids=query)))
                workers.append(dict(worker_id=arm+'/'+stage,start=start,launch=launch,complete=persisted,exit_proven=True))
                stages.append(dict(arm=arm,stage=stage,actual_fit_calls=1,persisted=persisted,diagnostics=persisted,training_graph=self.graph(name,rows[stage],model,arm)))
                attempt='attempt_'+str(pid);coldname=name+'/COLD_ATTEMPTS/'+attempt;ci=self.native_identity(pid,'cold',arm,stage,attempt);pid+=1
                fresh=self.bytes(coldname+'/FRESH.npy',self.pipe.ref(exp).read_bytes());cs=self.json(coldname+'/START.json',ci);cl=self.json(coldname+'/LAUNCH.json',{k:ci[k] for k in ('pid','create_time','executable','cmdline')})
                receipt=self.json(coldname+'/RECEIPT.json',dict(status='ONE_FRESH_REAL_STATE_EXACT',identity=ci,science_sha256=self.c['runtime_interface']['science_ref']['sha256'],model_sha256=model['sha256'],input_sha256=inp['sha256'],expected_sha256=exp['sha256'],fresh_sha256=fresh['sha256'],persisted_sha256=persisted['sha256'],actual_fit_calls=0,model_restores=1,query_truth_decoded=0,order_exact=True,batch_exact=True,fresh_exact=True))
                colds.append(dict(receipt=receipt,start=cs,launch=cl,model=model,input=inp,expected=exp,output=fresh,persisted=persisted,same_order_fresh_cold_exact=True))
        metrics=self.json(f'{fold}/actual_metrics.json',dict(parent=parent,control=control,child=child))
        return self.envelope('FIT_COMPLETE',fold=fold,same_fold_parent_recipe_sha256=self.c['parent_recipe_sha256'],exact_control_recipe_sha256=self.c['control_recipe_sha256'],support_ref=self.support[fold],outer_labels_decoded=False,official_feedback_used_for_fit=False,external_data_or_weights_used=False,fit_workers=workers,stages=stages,cold_states=colds,metric_evidence=dict(ref=metrics,pointers={k:[k] for k in ('parent','control','child')}),metric_name=self.c['metric_name'],metric_scope='reused_fold_local_not_official')
    def package(self,old_ids=False,serving_drift=False):
        item=super().package(old_ids=old_ids);deployment=item['deployment'];oldcold=deployment['cold']
        model=self.json('deployment/MODEL.json',dict(scope='SYNTHETIC_FULLFIT_MODEL_ONLY'))
        inp=oldcold['input'];expected=oldcold['expected'];curves=self.json('deployment/CURVES.json',dict(kind='ONE_TERMINAL_FIT_NO_EPOCH_SELECTION',query_metrics_absent=True));settings=self.json('deployment/SETTINGS.json',dict(arm='child',stage='full'))
        identity=self.native_identity(800,'fit','child','full');start=self.json('deployment/START.json',identity);launch=self.json('deployment/LAUNCH.json',{k:identity[k] for k in ('pid','create_time','executable','cmdline')})
        persisted=self.json('deployment/PERSISTED.json',dict(status='MODEL_INPUT_EXPECTED_CURVES_SAVED_BEFORE_COLD',identity=identity,actual_fit_calls=1,sparse_solves=1,optimizer_updates=0,vjp_calls=0,epochs=0,query_truth_decoded=0,science_sha256=self.c['runtime_interface']['science_ref']['sha256'],stage_boundary=dict(fit_ids=self.ids,query_ids=self.testids),files={pathlib.Path(v['path']).name:v['sha256'] for v in (model,inp,expected,curves,settings)}))
        graph=self.graph('deployment',self.ids,model,'child');item['serving_graph']=graph
        if serving_drift:
            body=self.pipe.read(graph);body['members'][0]['calibration_parameters_ref']=self.json('deployment/wrong_calibration.json',dict(scale=2.,offset=0.));item['serving_graph']=self.json('deployment/serving_graph.json',body)
        attempt='attempt_900';name='deployment/COLD_ATTEMPTS/'+attempt;ci=self.native_identity(900,'cold','child','full',attempt);fresh=self.bytes(name+'/FRESH.npy',self.pipe.ref(expected).read_bytes());cs=self.json(name+'/START.json',ci);cl=self.json(name+'/LAUNCH.json',{k:ci[k] for k in ('pid','create_time','executable','cmdline')})
        receipt=self.json(name+'/RECEIPT.json',dict(status='ONE_FRESH_REAL_STATE_EXACT',identity=ci,science_sha256=self.c['runtime_interface']['science_ref']['sha256'],model_sha256=model['sha256'],input_sha256=inp['sha256'],expected_sha256=expected['sha256'],fresh_sha256=fresh['sha256'],persisted_sha256=persisted['sha256'],actual_fit_calls=0,model_restores=1,query_truth_decoded=0,order_exact=True,batch_exact=True,fresh_exact=True))
        deployment.update(model=model,diagnostics=persisted,training_graph=graph,fit_worker=dict(start=start,launch=launch,complete=persisted,exit_proven=True),cold=dict(receipt=receipt,start=cs,launch=cl,model=model,input=inp,expected=expected,output=fresh,persisted=persisted,same_order_fresh_cold_exact=True))
        return item

class ContractTests(unittest.TestCase):
    def fixture(self):
        f=Fixture();CASES.append(str(f.root));return f
    def test_complete_protocol_then_immutable_zip_ready(self):
        f=self.fixture();f.through_qualified();s=f.advance('PACKAGE_VERIFIED',f.package())
        self.assertEqual(s['actual_counts']['fits'],9);self.assertEqual(f.pipe.readiness('MOCK_ONLY')['status'],'READY_ZIP')
        self.assertTrue(all(len(v['cold_process_identity_hashes'])==4 for v in s['folds'].values()))
    def test_legal_raw_graph_without_teacher_audits_and_without_deadline(self):
        f=self.fixture();f.c['deadline_asia_shanghai']=None;f.c['deadline_authority']='notimedwindow'
        for name in ('training_source_graph','deployed_source_graph','exact_control_source_graph'):f.c[name]['uses_teacher_or_meta']=False
        f.through_qualified();f.advance('PACKAGE_VERIFIED',f.package());r=f.pipe.readiness('MOCK_ONLY')
        self.assertEqual(r['status'],'READY_ZIP');self.assertTrue(r['notimedwindow']);self.assertEqual(r['deadline_checkpoints'],{})
    def test_legal_declared_extra_diagnostics_budget(self):
        f=self.fixture();f.extra=1;f.c['maximum_total_counts']['extra_vjps']=9
        f.through_qualified();s=f.advance('PACKAGE_VERIFIED',f.package());self.assertEqual(s['actual_counts']['extra_vjps'],9)
    def test_legal_zero_fit_control_and_five_declared_actual_fits(self):
        f=self.fixture()
        for name in ('training_source_graph','deployed_source_graph','exact_control_source_graph'):f.c[name]['uses_teacher_or_meta']=False
        for call in f.c['expected_fixed_calls']:
            if call['arm']=='control':call['actual_fit_calls']=0
        f.c['expected_workers'][0]['actual_fit_calls']=0
        for key in ('fits','supervised_updates','training_vjps'):f.c['maximum_total_counts'][key]=5
        f.through_qualified();s=f.advance('PACKAGE_VERIFIED',f.package());self.assertEqual(s['actual_counts']['fits'],5)
    def test_authorized_cap22_and_conservative_cap20_both_allowed(self):
        for cap in (20,22):
            f=self.fixture();settings=p.json_read(f.root/'SETTINGS.json');settings['total_cpu_cap']=22;p.store(f.root/'SETTINGS.json',settings)
            f.c['resource_contract']['total_core_cap']=cap;f.reviewed_admitted();self.assertEqual(f.state()['admitted_root_resource_settings']['frozen_experiment_cap'],cap)
    def test_beating_weak_control_while_losing_parent_stops(self):
        f=self.fixture();f.reviewed_admitted();s=f.advance('FIT_COMPLETE',f.fold('dev0',parent=4.,control=5.,child=4.5))
        self.assertTrue(s['stopped']);self.assertFalse(s['candidate_created']);self.assertEqual(f.pipe.readiness('MOCK_ONLY')['status'],'NOT_READY')
    def test_beating_parent_while_losing_exact_control_stops(self):
        f=self.fixture();f.reviewed_admitted();self.assertTrue(f.advance('FIT_COMPLETE',f.fold('dev0',parent=5.,control=4.,child=4.5))['stopped'])
    def test_missing_second_fold_cannot_qualify(self):
        f=self.fixture();f.reviewed_admitted();f.advance('FIT_COMPLETE',f.fold('dev0'))
        with self.assertRaises(p.Rejected):f.qualify()
        self.assertFalse(f.state()['candidate_created'])
    def test_source_receipt_is_not_fit(self):
        f=self.fixture();f.reviewed_admitted()
        with self.assertRaises(p.Rejected):f.pipe.advance('MOCK_ONLY','FIT_COMPLETE',f.c['source_ready_ref'])
        self.assertTrue(f.state()['held']);self.assertFalse(f.state()['stopped']);self.assertEqual(f.pipe.registry()['stopped_structures'],{})
    def test_old_IC01_cannot_reappear_as_new_fit(self):
        f=self.fixture();f.reviewed_admitted();item=f.fold('dev0');item['experiment_id']='IC01_OLD'
        with self.assertRaises(p.Rejected):f.advance('FIT_COMPLETE',item)
    def test_teacher_inner_eval_leak_rejected_despite_positive_metrics(self):
        f=self.fixture();f.reviewed_admitted()
        with self.assertRaises(p.Rejected):f.advance('FIT_COMPLETE',f.fold('dev0',leak=True))
    def test_global_oof_resplit_rejected_despite_positive_metrics(self):
        f=self.fixture();f.reviewed_admitted()
        with self.assertRaises(p.Rejected):f.advance('FIT_COMPLETE',f.fold('dev0',resplit=True))
    def test_serving_calibration_drift_rejected_after_two_good_folds(self):
        f=self.fixture();f.through_qualified()
        with self.assertRaises(p.Rejected):f.advance('PACKAGE_VERIFIED',f.package(serving_drift=True))
        self.assertEqual(f.pipe.readiness('MOCK_ONLY')['status'],'NOT_READY')
    def test_322_old_ids_rejected_even_with_correct_row_count(self):
        f=self.fixture();f.through_qualified()
        with self.assertRaises(p.Rejected):f.advance('PACKAGE_VERIFIED',f.package(old_ids=True))
    def test_freshcold_identity_replay_rejected(self):
        f=self.fixture();f.reviewed_admitted();item=f.fold('dev0');item['cold_states'][1]=item['cold_states'][0]
        with self.assertRaises(p.Rejected):f.advance('FIT_COMPLETE',item)
    def test_negative_recipe_seed_rotation_cannot_restart(self):
        f=self.fixture();f.reviewed_admitted();f.advance('FIT_COMPLETE',f.fold('dev0',parent=4.,control=5.,child=4.5))
        c=copy.deepcopy(f.c);c['experiment_id']='MOCK_RESCUE';c['recipe_id']='NEW_ID';c['recipe']['seed']+=1
        with self.assertRaises(p.Rejected):f.pipe.initialize(c)
    def test_five_minute_real_deadline_gate_reports_not_ready(self):
        f=self.fixture();f.init();deadline=p.timestamp(f.c['deadline_asia_shanghai']);f.time=deadline-timedelta(minutes=9)
        first=f.pipe.readiness('MOCK_ONLY');self.assertEqual(first['deadline_checkpoints']['T_MINUS_10_MINUTES']['status'],'NOT_READY')
        f.time=deadline-timedelta(minutes=5);second=f.pipe.readiness('MOCK_ONLY')
        self.assertEqual(second['deadline_checkpoints']['T_MINUS_5_MINUTES']['status'],'NOT_READY');self.assertFalse(second['candidate_created'])
        f.time=deadline+timedelta(seconds=1)
        with self.assertRaises(p.Rejected):f.advance('REVIEWED',f.envelope('REVIEWED'))
    def test_ton_min_cannot_be_relabelled_after_training(self):
        f=self.fixture();f.c['units']['tap_time_len']='SECOND'
        with self.assertRaises(p.Rejected):f.init()
    def test_zip_removed_after_verification_is_not_ready(self):
        f=self.fixture();f.through_qualified();f.advance('PACKAGE_VERIFIED',f.package());selfpath=f.pipe.ref(f.state()['package']['zip'])
        # Move only this isolated synthetic artifact within its own test folder.
        selfpath.rename(selfpath.with_suffix('.removed'))
        self.assertEqual(f.pipe.readiness('MOCK_ONLY')['status'],'NOT_READY')
    def test_actual_old_failure_replay_never_creates_candidate(self):
        report=p.replay_legacy_failures(root=p.LEGACY_R,home=H)
        self.assertTrue(all(row['release_allowed'] is False for row in report['replayed']));self.assertEqual(report['actual_fit_calls'],0)
        fixed12=next(row for row in report['replayed'] if 'FIXED12' in row['artifact']['path'])
        self.assertFalse(fixed12['beats_parent']);self.assertFalse(fixed12['beats_exact_control']);self.assertGreater(fixed12['metrics']['child'],fixed12['metrics']['parent'])
    def test_bound_data_drift_cannot_leave_ready_candidate(self):
        f=self.fixture();f.through_qualified();f.advance('PACKAGE_VERIFIED',f.package());f.pipe.ref(f.c['data_ref']).write_bytes(b'changed fixture data')
        result=f.pipe.readiness('MOCK_ONLY');self.assertEqual(result['status'],'NOT_READY');self.assertFalse(result['candidate_created']);self.assertTrue(f.state()['held']);self.assertFalse(f.state()['stopped'])
    def test_source_only_config_uninitialized_is_honest_not_ready(self):
        f=self.fixture();result=f.pipe.readiness('NOT_INITIALIZED');self.assertEqual(result['status'],'NOT_READY');self.assertIsNone(result['zip'])
    def test_real_json_graph_four_states_four_cold_without_epoch_terminal(self):
        f=GraphFixture();CASES.append(str(f.root));f.through_qualified();s=f.state()
        self.assertEqual(s['actual_counts']['fits'],8);self.assertEqual(s['actual_counts']['sparse_solves'],4);self.assertEqual(s['actual_counts']['training_vjps'],0)
        self.assertTrue(all(len(v['cold_process_identity_hashes'])==4 for v in s['folds'].values()));self.assertFalse(s['candidate_created'])
    def test_native_json_graph_package_fullfit_and_cold_bound_after_qualification(self):
        f=GraphFixture();CASES.append(str(f.root));f.through_qualified();s=f.advance('PACKAGE_VERIFIED',f.package())
        self.assertEqual(s['actual_counts']['fits'],9);self.assertEqual(s['actual_counts']['sparse_solves'],5);self.assertEqual(f.pipe.readiness('MOCK_ONLY')['status'],'READY_ZIP')
    def test_native_json_graph_prequalification_fullfit_cannot_package(self):
        f=GraphFixture();CASES.append(str(f.root));f.through_qualified();item=f.package();worker=item['deployment']['fit_worker'];start=f.pipe.read(worker['start']);start['create_time']=p.timestamp(f.state()['stage_utc']['ADMITTED']).timestamp()
        worker['start']=f.refresh(worker['start'],start);launch={k:start[k] for k in ('pid','create_time','executable','cmdline')};worker['launch']=f.refresh(worker['launch'],launch);complete=f.pipe.read(worker['complete']);complete['identity']=start;worker['complete']=f.refresh(worker['complete'],complete);item['deployment']['diagnostics']=worker['complete']
        with self.assertRaises(p.Rejected):f.advance('PACKAGE_VERIFIED',item)
        self.assertEqual(f.pipe.readiness('MOCK_ONLY')['status'],'NOT_READY');self.assertTrue(f.state()['held']);self.assertFalse(f.state()['stopped'])
    def test_json_graph_cold_wrong_entrypoint_fails_hold(self):
        f=GraphFixture();CASES.append(str(f.root));f.reviewed_admitted();item=f.fold('dev0');cold=item['cold_states'][0]
        for key in ('receipt','start','launch'):
            value=f.pipe.read(cold[key]);identity=value['identity'] if key=='receipt' else value;identity['cmdline'][4]=str(f.pipe.ref(f.c['runtime_interface']['fit_worker_ref']));cold[key]=f.refresh(cold[key],value)
        with self.assertRaises(p.Rejected):f.advance('FIT_COMPLETE',item)
        self.assertTrue(f.state()['held']);self.assertEqual(f.pipe.registry()['stopped_structures'],{})
    def test_engineering_incomplete_can_be_repaired_without_new_fit(self):
        f=self.fixture();f.reviewed_admitted();item=f.fold('dev0');complete=copy.deepcopy(item);item['cold_states']=item['cold_states'][:-1]
        with self.assertRaises(p.Rejected):f.advance('FIT_COMPLETE',item)
        self.assertTrue(f.state()['held']);self.assertFalse(f.state()['stopped']);self.assertEqual(f.state()['actual_counts']['fits'],0)
        complete['root_authorized_zero_fit_evidence_repair']=True
        s=f.advance('FIT_COMPLETE',complete);self.assertFalse(s['held']);self.assertEqual(s['actual_counts']['fits'],4)
    def test_hold_cannot_authorize_an_automatic_fit_retry(self):
        f=self.fixture();f.reviewed_admitted();item=f.fold('dev0');item['cold_states']=[]
        with self.assertRaises(p.Rejected):f.advance('FIT_COMPLETE',item)
        new=f.fold('dev0');new['root_authorized_zero_fit_evidence_repair']=True
        with self.assertRaises(p.Rejected):f.advance('FIT_COMPLETE',new)
        self.assertFalse(f.state()['stopped']);self.assertTrue(f.state()['held'])
    def test_each_engineering_hold_uses_its_own_existing_fit_cutoff(self):
        f=self.fixture();f.reviewed_admitted()
        for fold in ('dev0','dev1'):
            complete=f.fold(fold);incomplete=copy.deepcopy(complete);incomplete['cold_states']=[]
            with self.assertRaises(p.Rejected):f.advance('FIT_COMPLETE',incomplete)
            complete['root_authorized_zero_fit_evidence_repair']=True;f.advance('FIT_COMPLETE',complete)
            self.assertNotIn('first_hold_utc',f.state())
        f.qualify();self.assertEqual(f.state()['actual_counts']['fits'],8);self.assertFalse(f.state()['held'])
    def test_exact_science_stop_not_family_and_not_renaming_rescue(self):
        f=self.fixture();f.reviewed_admitted();f.advance('FIT_COMPLETE',f.fold('dev0',parent=4.,control=5.,child=4.5))
        renamed=copy.deepcopy(f.c);renamed['experiment_id']='RENAMED';renamed['recipe_id']='RENAMED';renamed['recipe']['mechanism_id']='COSMETIC_ALIAS';renamed['recipe']['learning_rate']=.02
        with self.assertRaises(p.Rejected):f.pipe.initialize(renamed)
        different=copy.deepcopy(renamed);different['experiment_id']='DIFFERENT_REPRESENTATION';different['recipe_id']='DIFFERENT_REPRESENTATION';different['scientific_identity']['representation']='genuinely_different_fixture_representation'
        self.assertEqual(f.pipe.initialize(different)['state'],'SOURCE_READY')
    def test_verified_actual_budget_exhaustion_stops_exact_recipe(self):
        f=self.fixture();f.extra=1;f.reviewed_admitted()
        with self.assertRaises(p.BudgetExhausted):f.advance('FIT_COMPLETE',f.fold('dev0'))
        self.assertTrue(f.state()['stopped']);self.assertEqual(f.state()['actual_counts']['extra_vjps'],4);self.assertEqual(len(f.pipe.registry()['stopped_structures']),1)
    def test_json_graph_correct_model_cannot_hide_wrong_native_fit_rows(self):
        f=GraphFixture();CASES.append(str(f.root));f.reviewed_admitted();item=f.fold('dev0');stage=item['stages'][0];value=f.pipe.read(stage['persisted']);value['stage_boundary']['fit_ids'].append(f.ids[10]);updated=f.refresh(stage['persisted'],value)
        for worker in item['fit_workers']:
            if worker['complete']==stage['persisted']:worker['complete']=updated
        for cold in item['cold_states']:
            if cold['persisted']==stage['persisted']:
                receipt=f.pipe.read(cold['receipt']);receipt['persisted_sha256']=updated['sha256'];cold['receipt']=f.refresh(cold['receipt'],receipt);cold['persisted']=updated
        stage['diagnostics']=stage['persisted']=updated
        with self.assertRaises(p.Rejected):f.advance('FIT_COMPLETE',item)
        self.assertTrue(f.state()['held']);self.assertFalse(f.state()['stopped'])
    def test_actual_graph_external_observation_never_backdates_admission(self):
        f=self.fixture();actual=p.R/'model_dream'/'graph_diffusion';report=actual/'REPORT.json';pair=actual/'PAIR_COMPLETE.json'
        if not report.exists():self.skipTest('Actual completed graph report absent')
        pipe=p.Pipeline(f.root/'observer_state',root=p.R)
        report_ref=dict(path=str(report.relative_to(p.R)),sha256=p.sha(report));pair_ref=dict(path=str(pair.relative_to(p.R)),sha256=p.sha(pair))
        observation=pipe.observe_existing_graph_negative('EXTERNAL_ACTUAL_ONLY',report_ref,pair_ref);readiness=pipe.readiness('EXTERNAL_ACTUAL_ONLY')
        self.assertEqual(observation['external_actual_fit_calls'],4);self.assertEqual(readiness['pipeline_adopted_fit_calls'],0);self.assertEqual(readiness['state'],'UNINITIALIZED');self.assertEqual(readiness['status'],'NOT_READY')
        self.assertFalse(pipe.state_path('EXTERNAL_ACTUAL_ONLY').exists());self.assertFalse(pipe.config_path('EXTERNAL_ACTUAL_ONLY').exists());self.assertFalse(observation['candidate_created'])

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests);stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    report=dict(status='STDLIB_CONTRACT_TESTS_PASS' if result.wasSuccessful() else 'STDLIB_CONTRACT_TESTS_FAILED',test_count=result.testsRun,failures=len(result.failures),errors=len(result.errors),output=stream.getvalue(),fixture_roots=CASES,
      pipeline_sha256=PIPELINE_LOADED_SHA,tests_sha256=TEST_LOADED_SHA,numeric_imports=sorted({'numpy','torch','pandas'} & (set(sys.modules)-BEFORE_NUMERIC)),actual_fit_calls=0,official_csv_data_rows_decoded=0,official_target_values_decoded=0,model_loads=0,real_child_processes=0,new_actual_candidates=0,scope='Synthetic mock protocol contracts plus real prior negative metadata replay; no scientific performance claim')
    p.store(H/'TEST_RESULTS.json',report);print(json.dumps(report,ensure_ascii=False));sys.exit(0 if result.wasSuccessful() else 1)
