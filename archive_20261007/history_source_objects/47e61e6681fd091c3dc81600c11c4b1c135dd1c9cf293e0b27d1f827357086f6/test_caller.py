"""Stdlib mock/AST interface qualification; zero official rows, fits or processes."""
import ast, copy, hashlib, importlib.util, json, pathlib, sys, time, difflib
H=pathlib.Path(__file__).resolve().parent;P=H.parent;R=P.parents[1]
started=time.monotonic();groups=[]
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def check(name,value):
    if not value:raise AssertionError(name)
    groups.append(name)
def rejected(name,fn):
    try:fn()
    except ValueError:groups.append(name)
    else:raise AssertionError(name)

before=set(sys.modules);helper=load(H/'run.py','_source_only_changed_caller');contract=helper.qualification
check('caller_load_has_no_numpy_torch_import',not ({'numpy','torch'} & (set(sys.modules)-before)))
rejected('no_runtime_ROOT_GATE_no_numerical_admission',helper.gate)
check('scientific_and_runtime_ROOT_GATE_remain_root_only_absent',not (P/'ROOT_GATE.json').exists() and not (H/'ROOT_GATE.json').exists())

def result(stage='selection',chosen=32,init='paired_initial',weights='paired_fitX'):
    n=32 if stage=='selection' else chosen
    curves=[dict(epoch=i,**({'supervised_optimizer_updates':i} if i else {})) for i in range(n+1)]
    if stage=='selection':
        for i in [0,32]:curves[i]['selection_time_mae_min']=10.-i*.01
    detail=dict(optimizer_steps=64 if n else 0,training_weight_VJPs=64 if n else 0)
    if n:detail.update(weight_trajectory=[dict(step=i) for i in range(65)],trained_on_X_only=True,labels_and_parent_used=False,weight_min=.5,weight_max=2.,weight_mean=1.,ESS=50.,weights_sha256=weights)
    else:detail['reason']='ownrefit_selected_parent0_skips_both_optimizers'
    return dict(curves=curves,selected_settings=dict(arm='uniform',epochs=chosen),diagnostics=dict(fit_rows=100,actual_passes=n,optimizer_updates=n,training_primary_VJPs=n,weight_optimizer_updates=64 if n else 0,training_weight_VJPs=64 if n else 0,extra_diagnostic_VJPs=0,initial_parameter_sha256=init if n else None,used_weights_sha256='used_weights' if n else None,weight_learning=detail))
selection=result();settings=selection['selected_settings']
sq=contract.qualify_returned_stage(selection,'selection',True)
fq=contract.qualify_returned_stage(result('refit'),'refit',True,settings)
z=result('refit',0);zq=contract.qualify_returned_stage(z,'refit',True,z['selected_settings'])
check('genuine32primary64weight_counters_sum96',sq['training_loss_vjps']==96 and fq['training_loss_vjps']==96)
check('refit0_truly_skips_both_clocks',zq['training_loss_vjps']==0 and zq['optimizer_updates']==0 and zq['weight_optimizer_updates']==0)
pq=contract.qualify_pair([sq,fq,copy.deepcopy(sq),copy.deepcopy(fq)])
check('pair4calls128primary256weight384VJP',pq['actual_fit_calls']==4 and pq['optimizer_updates']==128 and pq['weight_optimizer_updates']==256 and pq['training_loss_vjps']==384)
pq0=contract.qualify_pair([sq,zq,copy.deepcopy(sq),copy.deepcopy(zq)])
check('two_parent0_ownrefits_real192VJP_no_fabricated384',pq0['optimizer_updates']==64 and pq0['weight_optimizer_updates']==128 and pq0['training_loss_vjps']==192)
rejected('qualification_requires_raw_persistence',lambda:contract.qualify_returned_stage(selection,'selection',False))
for name,key,bad in [('bool_counter','optimizer_updates',True),('missing_primary_work','training_primary_VJPs',31),('diagnostic_VJP','extra_diagnostic_VJPs',1),('wrong_weight_clock','weight_optimizer_updates',63)]:
    v=copy.deepcopy(selection);v['diagnostics'][key]=bad
    rejected(name+'_rejected',lambda v=v:contract.qualify_returned_stage(v,'selection',True))
v=copy.deepcopy(selection);v['curves'][16]['selection_time_mae_min']=8.
rejected('intermediate_inner_selection_rejected',lambda:contract.qualify_returned_stage(v,'selection',True))
v=copy.deepcopy(selection);v['diagnostics']['weight_learning']['weight_trajectory'].pop()
rejected('incomplete_weight_curves_rejected',lambda:contract.qualify_returned_stage(v,'selection',True))
v=copy.deepcopy(z);v['diagnostics']['weight_optimizer_updates']=64
rejected('parent0_hidden_weight_work_rejected',lambda:contract.qualify_returned_stage(v,'refit',True,z['selected_settings']))
v=copy.deepcopy(fq);v['initial_parameter_sha256']='mismatch'
rejected('paired_commoninit_mismatch_rejected',lambda:contract.qualify_pair([sq,fq,copy.deepcopy(sq),v]))
v=copy.deepcopy(sq);v['weight_learning']['weights_sha256']='mismatch'
rejected('paired_Xonly_weights_mismatch_rejected',lambda:contract.qualify_pair([sq,fq,v,copy.deepcopy(fq)]))

source=(H/'run.py').read_text('utf-8');tree=ast.parse(source)
functions={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
proxy=functions['StagePersistProxy'];calls=[n for n in ast.walk(proxy) if isinstance(n,ast.Call)]
persist_line=next(n.lineno for n in calls if isinstance(n.func,ast.Name) and n.func.id=='persist_stage')
qualify_line=next(n.lineno for n in calls if isinstance(n.func,ast.Attribute) and n.func.attr=='qualify_returned_stage')
check('persist_complete_raw_states_precedes_counter_qualification',persist_line<qualify_line)
persist=ast.get_source_segment(source,functions['persist_stage'])
check('persist_both_models_input_expected_curves_before_receipt',all(s in persist for s in ['terminal_model','model.save','_INPUT.npz','_EXPECTED.npy','_CURVES.json','_DIAGNOSTICS.json','_SETTINGS.json','_PERSISTED.json']))
actual=ast.get_source_segment(source,functions['actual_arm'])
check('original_worker_learning_calls_exact_selective_labels_bounds',all(s in actual for s in ['worker.learning_calls','decoder.selective_targets','np.isnan(y[va]).all()','len(a)!=1100','len(b)!=276','len(tr)!=1376','len(va)!=689']))
worker_call=next(n for n in ast.walk(functions['actual_arm']) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='worker' and n.func.attr=='learning_calls')
check('caller_uses_protocol_fixed2026100309_predictor_seed',isinstance(worker_call.args[7],ast.Constant) and worker_call.args[7].value==2026100309)
worker_tree=ast.parse((R/'worker_template.py').read_text('utf-8'))
learning_node=next(n for n in worker_tree.body if isinstance(n,ast.FunctionDef) and n.name=='learning_calls')
namespace={};exec(compile(ast.Module(body=[learning_node],type_ignores=[]),'<unchanged_worker_learning_calls_mock>','exec'),namespace)
class MockMatrix:
    def __getitem__(self,index):return ('targetfree_mock_slice',index)
class MockModule:
    def __init__(self):self.calls=[]
    def fit_predict(self,*args,**kwargs):
        self.calls.append((args,kwargs));return dict(selected_settings=dict(epochs=32))
mock_module=MockModule()
namespace['learning_calls'](mock_module,dict(arm='uniform'),MockMatrix(),MockMatrix(),dict(selection_train_oof='pa',selection_valid_pred='pb',train_oof='pt',valid_pred='pv'),['mock_field'],dict(selection_train_idx='a',selection_valid_idx='b',train_idx='tr',valid_idx='va'),worker_call.args[7].value)
check('unchanged_worker_forwards_same_fixedseed_to_both_stage_calls',len(mock_module.calls)==2 and all(args[7]==2026100309 for args,kwargs in mock_module.calls))
check('worker_refit_mock_has_selectedsettings_and_no_query_truth', 'selection_y' in mock_module.calls[0][1] and 'selected_settings' in mock_module.calls[1][1] and 'selection_y' not in mock_module.calls[1][1])
check('lazy_backend_after_runtime_gate_and_reservation',actual.index('g=gate();verify_launch_reservation()')<actual.index('wrapper._backend()'))
pair=ast.get_source_segment(source,functions['pair'])
check('both_fit_workers_exit_and_pair_counters_before_any_cold',pair.index('qualification.qualify_pair')<pair.index("'--resume-cold'") and pair.index('while pending or running')<pair.index('qualification.qualify_pair'))
check('four_labels_times_two_arms_eight_fresh_cold',"('selected','selection_terminal','refit','refit_terminal')" in ast.get_source_segment(source,functions['finish_cold']) and "for arm in ('uniform','decorrelated'):" in pair)
check('fixed_probe_no_fit_no_autograd_VJP', 'no_grad()' in ast.get_source_segment(source,functions['fixed_probe_diagnostics']) and 'module.fit_predict' not in ast.get_source_segment(source,functions['fixed_probe_diagnostics']))
check('all3heavy_modes_use_source_lazy_backend',source.count('module=wrapper._backend()')==3)
check('no_legacy_counter_or_arm_names',all(s not in source for s in ["['training_VJP_calls']","('unadapted','adapted')","model.values("]))
check('new_source_manifest_stays_exact',all(sha(P/name)==meta['sha256'] for name,meta in json.loads((P/'MANIFEST.json').read_text('utf-8-sig'))['files'].items()))

ancestor=R/'model_dream/frozen_episodic_94131dfff7a6/actual_engineering/run.py'
legacy=ancestor.read_text('utf-8');legacy_tree=ast.parse(legacy)
old={n.name:n for n in legacy_tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
unchanged=['sha','free','json_scalar','write','load','process_lookup','verify_persisted','exclusive_start','new_guard','persist_stage','launch_receipt','cold_checks','finish_cold','write_failure_preserved','record_failure','verify_launch_reservation','StagePersistProxy']
check('17inherited_primitives_byte_AST_unchanged',all(ast.dump(functions[name])==ast.dump(old[name]) for name in unchanged))
(H/'CHANGED_INTERFACE.diff').write_text(''.join(difflib.unified_diff(legacy.splitlines(True),source.splitlines(True),fromfile=str(ancestor),tofile=str(H/'run.py'))),'utf-8')
report=dict(status='STDLIB_CHANGED_INTERFACE_MOCK_AST_PASS_ZERO_ACTUAL',checks=groups,count=len(groups),helper_sha256=sha(H/'run.py'),contract_sha256=sha(P/'runtime_contract.py'),test_sha256=sha(__file__),ancestor_sha256=sha(ancestor),source_sha256=sha(P/'source.py'),wrapper_sha256=sha(P/'main.py'),manifest_sha256=sha(P/'MANIFEST.json'),actual_fit_calls=0,official_target_decodes=0,numerical_imports=0,model_loads=0,real_child_processes=0,predictor_seed=2026100309,mock_worker_forwarding_calls=2,unchanged_ancestor_functions=unchanged,elapsed_seconds=time.monotonic()-started)
helper.write(H/'GENERATED_CALLER_REPORT.json',report)
helper.write(H/'SOURCE_READY.json',dict(status='RUNTIME_SOURCE_READY_ZERO_ACTUAL_ROOT_GATE_ABSENT',completed_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),helper_sha256=sha(H/'run.py'),counter_contract_sha256=sha(P/'runtime_contract.py'),source_manifest_sha256=sha(P/'MANIFEST.json'),generated_caller_report_sha256=sha(H/'GENERATED_CALLER_REPORT.json'),actual_fit_calls=0,root_gate_created=False,science_source_unchanged=True,changed_interface_checks=len(groups)))
print(json.dumps(report))
