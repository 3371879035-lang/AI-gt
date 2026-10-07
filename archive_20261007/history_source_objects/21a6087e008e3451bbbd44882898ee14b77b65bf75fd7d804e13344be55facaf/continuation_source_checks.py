"""Necessary source and synthetic dispatcher gates; never open official FIT."""
from pathlib import Path
import ast,importlib.util,json,sys,tempfile,types,hashlib

HERE=Path(__file__).resolve().parent
FILES=('after_cache.py','composed_risk_head.py','head_common.py','head_prepare.py',
       'head_worker.py','head_metric.py','head_dispatcher.py','synthetic_checks.py',
       'test_head_metric_protocol.py','warm_channel_coupling_original.py',
       'continuation_source_checks.py')

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def demand(value,message):
    if not value:raise AssertionError(message)

def source_gate():
    trees={n:ast.parse((HERE/n).read_text(encoding='utf-8-sig'),filename=n) for n in FILES}
    for n in FILES:compile((HERE/n).read_text(encoding='utf-8-sig'),n,'exec')
    worker=trees['head_worker.py'];calls=[n for n in ast.walk(worker) if isinstance(n,ast.Call)]
    packets=[n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='packet']
    literal_fields=[ast.literal_eval(n.args[1]) for n in packets]
    demand(literal_fields==[('fit_x','fit_y','fit_ids','fit_idx','fit_parent','names'),('query_x','query_ids','query_parent','names')], 'Worker data opens are not exactly two isolated packets')
    modelcalls=[n for n in calls if isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='head' and n.func.attr.startswith('fit_')]
    demand(len(modelcalls)==1 and modelcalls[0].func.attr=='fit_train_unlabelled','Legacy selector entered worker')
    demand(not any(k.arg in {'selection_y','query_y','outer_y','selected_settings'} for k in modelcalls[0].keywords),'Target or selection entered unlabelled model call')
    archive=next(n for n in ast.walk(worker) if isinstance(n,ast.FunctionDef) and n.name=='archive')
    demand([a.arg for a in archive.args.args]==['model','prediction','row','training_state'],'Archive callback omits real training state')
    worker_source=ast.unparse(worker)
    demand('torch.save(training_state, statepath)' in worker_source and 'torch.set_rng_state(live_rng)' in worker_source and 'resume_state=resume_state' in worker_source and 'training_binding=binding' in worker_source,'Actual optimizer/RNG save or strict resume binding absent')
    prepare=trees['head_prepare.py'];extractions=[n for n in ast.walk(prepare) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='fields' for t in n.targets)]
    demand(len(extractions)==1 and 'selection_y' not in ast.literal_eval(extractions[0].value),'Prepare extracts query labels')
    hashes=[n for n in ast.walk(prepare) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in {'check','sha'}]
    demand(not any(any(isinstance(a,ast.Subscript) and isinstance(a.value,ast.Name) and a.value.id=='oj' and isinstance(a.slice,ast.Constant) and a.slice.value=='context' for a in n.args) for n in hashes),'Prepare hashes complete legacy label archive')
    dispatcher=trees['head_dispatcher.py'];locks=[n for n in ast.walk(dispatcher) if isinstance(n,ast.With) and any(isinstance(i.context_expr,ast.Call) and isinstance(i.context_expr.func,ast.Attribute) and i.context_expr.func.attr=='start_lock' for i in n.items)]
    demand(len(locks)==1,'Dispatcher must use one shared admission transaction')
    body=ast.unparse(locks[0]);demand('resource_snapshot(limit=14' in body and 'subprocess.Popen(' in body and 'resources.save(alias, live)' in body and 'resources.save(root / \'HEAD_LIVE.json\', live)' in body,'Spawn+both LIVE registrations not inside shared14 lock')
    demand('fit_predict' not in ast.unparse(dispatcher),'Dispatcher may not optimize or select')
    return dict(parsed_sources=len(FILES),worker_packet_fields=literal_fields,worker_only_unlabelled_model_call=True,prepare_never_extracts_or_hashes_selection_archive=True,shared14_spawn_and_HEAD_SID_registration_under_lock=True,actual_training_state_saved_with_source_packet_binding=True,saved_model_replay_preserves_live_torch_RNG=True,explicit_resume_only_latest_committed_state=True)

def absent_cache_gate():
    module=load('_after_cache_source_gate',HERE/'after_cache.py')
    with tempfile.TemporaryDirectory(prefix='head_no_cache_') as td:
        root=Path(td);session=root/'SESSION.json';output=root/'output'
        absent=module.after_cache(session,output)
        session.write_text('{}',encoding='utf-8');no_ready=module.after_cache(session,output)
        (root/'READY.json').write_text('{}',encoding='utf-8');no_completion=module.after_cache(session,output)
        demand(not output.exists(),'No-cache handoff created output')
        for value in (absent,no_ready,no_completion):demand(value['head_optimizer_started'] is False and value['no_head_launch'] is True,'Absent cache did not fail closed')
    demand('torch' not in sys.modules and 'composed_risk_head' not in sys.modules,'No-cache path imported model/torch')
    return dict(no_SESSION_noop=absent,SESSION_without_READY_noop=no_ready,READY_without_COMPLETED_noop=no_completion,torch_or_model_imported=False)

def dispatcher_gate():
    # No real resources/lock/PIDs/subprocesses/data are touched by this fixture.
    with tempfile.TemporaryDirectory(prefix='head_dispatcher_synthetic_') as td:
        root=Path(td);task=root/'task';output=task/'head';output.mkdir(parents=True)
        alias=task/'baseline_recovery/composed_risk_v1/LIVE.json';alias.parent.mkdir(parents=True)
        mock=types.ModuleType('resource_gate');mock.TASK_ROOT=task
        def write(p,value):
            p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value),encoding='utf-8')
        mock.read=read;mock.save=write;mock.alive=lambda rec:rec.get('synthetic_alive',False)
        prior=sys.modules.get('resource_gate');sys.modules['resource_gate']=mock
        try:module=load('_head_dispatcher_source_gate',HERE/'head_dispatcher.py')
        finally:
            if prior is None:del sys.modules['resource_gate']
            else:sys.modules['resource_gate']=prior
        jobs=[]
        for n in range(6):
            jp=root/('job'+str(n)+'.json');out=output/'artifacts'/str(n);out.mkdir(parents=True);write(out/'RESULT.json',{})
            write(jp,dict(id='job'+str(n),out=str(out)));jobs.append(str(jp))
        cache=root/'cache_driver.json';write(cache,dict(synthetic_alive=True))
        sessionpath=root/'HEAD_SESSION.json';write(sessionpath,dict(root=str(output),snapshot=str(root/'snapshot'),sources={},runtime_session_path=str(root/'HEAD_RUNTIME.json'),runtime_session_sha256='synthetic',metric_session_path=str(root/'METRIC_SESSION.json'),metric_session_sha256='synthetic',cache_completed_path=str(root/'COMPLETED.json'),cache_completed_sha256='synthetic',cache_driver_path=str(cache),shared_LIVE_path=str(alias),python='synthetic-never-executed',max_local_workers=6))
        module.sources=lambda s:None;module.check=lambda *a:None;module.verify_runtime=lambda p:dict(jobs=jobs,sources={});module.identity=lambda:dict(pid=-1,created=-1,exe='synthetic',cmdline=['synthetic'])
        checked=[];module.completed=lambda jp,rt:checked.append(str(jp)) or {}
        invocations=[]
        def execute(cmd,**kw):invocations.append(cmd);return types.SimpleNamespace(returncode=0)
        def deny_spawn(*a,**k):raise AssertionError('Fixture must never spawn or repeat completed heads')
        module.subprocess=types.SimpleNamespace(run=execute,Popen=deny_spawn,CREATE_NO_WINDOW=0,BELOW_NORMAL_PRIORITY_CLASS=0)
        try:module.run(sessionpath);raise AssertionError('Alive cache driver accepted')
        except ValueError as error:demand('Old cache driver' in str(error),'Wrong cache-alive denial')
        demand(not invocations and not checked,'Alive-cache failure crossed data/metric boundary')
        write(cache,dict(synthetic_alive=False));module.run(sessionpath)
        demand(len(checked)==6 and len(invocations)==1,'Completed6 did not gate before exactly one external metric')
        demand(read(output/'HEAD_TRAINING_GATE.json')['checkpoints_completed']==78 and read(output/'HEAD_COMPLETED.json')['trained_jobs']==6,'Wrong6/78 completion metadata')
        demand(read(alias)['running']=={} and read(output/'HEAD_LIVE.json')['running']=={},'Shared head LIVE not cleared on completed phase')
        try:module.run(sessionpath);raise AssertionError('Repeated completed head phase accepted')
        except ValueError as error:demand('Completed head phase' in str(error),'Wrong completed-phase denial')
        demand(len(invocations)==1,'Repeat invoked external metric twice')
    return dict(real_subprocesses_spawned=0,real_resource_or_lock_files_touched=False,cache_alive_denied_before_gates=True,completed_six_artifact_gates_before_one_fresh_metric=True,completed_phase_rerun_denied=True,shared_HEAD_SID_LIVE_finalized=True)

def main():
    static=source_gate();absent=absent_cache_gate();dispatcher=dispatcher_gate()
    tiny=read(HERE/'SYNTHETIC_CHECKS.json')
    demand(tiny.get('unlabelled_continuous_training_gate_passed') is True and tiny['official_rows_loaded'] is False,'Continuous14 tiny receipt missing')
    demand(tiny.get('strict_optimizer_RNG_resume_gate_passed') is True,'Actual optimizer/RNG split-run exact receipt required')
    report=dict(schema='C063_physical_unlabelled_head_source_gate_v2',status='source_checks_passed_actual_prepare_not_run',source_checks_passed=True,worker_physical_truth_absence_source_gate=True,source_AST_count=len(FILES),static_source_gate=static,no_cache_gate=absent,synthetic_dispatcher_gate=dispatcher,
        actual_FIT_optimizer_called=False,official_rows_loaded=False,actual_worker_executed=False,actual_worker_physical_truth_isolation_proved=False,head_READY=False,source_frozen=False,head_long_training_started=False,long_job_count=6,new_risk_count=2,fold_count=3,actual_prepare_short_call_count=12,actual_prepare_FIT_epochs=24,original_completed120_controls_reused=True,strict_optimizer_RNG_resume_gate_passed=True,
        source_sha256={n:sha(HERE/n) for n in FILES},tiny_gate_sha256=sha(HERE/'SYNTHETIC_CHECKS.json'))
    (HERE/'CONTINUATION_SOURCE_CHECKS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=report['status'],checks='AST11 + physical packet routing + no-cache3 + finite synthetic dispatcher',report_sha256=sha(HERE/'CONTINUATION_SOURCE_CHECKS.json'),actual_FIT_optimizer_called=False),ensure_ascii=False))

if __name__=='__main__':main()
