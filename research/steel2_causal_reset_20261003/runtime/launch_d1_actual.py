"""Freeze model-chosen D1 family and execute three exact arms concurrently."""
import datetime, hashlib, json, pathlib, shutil, subprocess, time
import psutil
ROOT=pathlib.Path(r'D:\AI+钢铁2\research\20261003_causal_reset')
STORE=ROOT/'model_execution'
ARMS=('frozen_body','full_implicit_body','stopped_head_body')
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text('utf-8-sig'))
def save(p,d):pathlib.Path(p).write_text(json.dumps(d,indent=2,ensure_ascii=True)+'\n','utf-8')
def alive(record):
    try:
        p=psutil.Process(record['pid'])
        return abs(p.create_time()-record['create_time'])<.01 and p.exe().lower()==record['exe'].lower() and p.cmdline()==record['cmdline']
    except (psutil.NoSuchProcess,psutil.AccessDenied):return False

controller=STORE/'ACTUAL_CONTROLLER.json'
if controller.exists() and alive(read(controller)):raise RuntimeError('own D1 controller already running')
me=psutil.Process()
record=dict(pid=me.pid,create_time=me.create_time(),exe=me.exe(),cmdline=me.cmdline(),time=datetime.datetime.now(datetime.timezone.utc).isoformat())
save(controller,record)
ready=read(STORE/'WORKER_SOURCE_READY.json')
if ready['status']!='SOURCE_READY_NOT_ACTUAL_TRAINING':raise ValueError('worker source readiness')
for name,digest in ready['source_files'].items():
    if sha(STORE/name)!=digest:raise ValueError('source changed '+name)
if sha(STORE/'WORKER_SYNTHETIC_CONTRACT_REPORT.json')!=ready['worker_contract_report_sha256']:raise ValueError('contracts drift')
if read(ROOT/'reviews/D1_REAL64_ROOT_REVIEW.json')['status']!='ROOT_REVIEWED_REAL64_X_ONLY_PASS_READY_FOR_SEPARATELY_REVIEWED_ACTUAL_WORKER':raise ValueError('no actual function proof')
independent=read(ROOT/'model_dream/D1_ACTUAL_ENTRY_READONLY_REVIEW.json')
if independent['confirmed_blockers']:raise ValueError('independent source blocker')
for name,b in independent['source_bindings'].items():
    if name!='runtime/d1_actual_entry.py' and sha(pathlib.Path(b['path']))!=b['sha256']:raise ValueError('review source changed '+name)
files=dict(ready['source_files'])
files.pop('test_worker_contracts.py') # Actual graph runtime, not test imports.
files['d1_actual_entry.py']=sha(ROOT/'runtime/d1_actual_entry.py')
sid=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
snapshot=STORE/'actual_snapshot'/sid;snapshot.mkdir(parents=True,exist_ok=True)
for name,digest in files.items():
    src=ROOT/'runtime/d1_actual_entry.py' if name=='d1_actual_entry.py' else STORE/name
    dest=snapshot/name
    if not dest.exists():shutil.copyfile(src,dest)
    if sha(dest)!=digest:raise ValueError('snapshot drift '+name)
protocol=ROOT/'model_dream/MODEL_D1_ACTUAL_FIXED_PROTOCOL.json'
if sha(protocol)!=ready['protocol_sha256']:raise ValueError('model protocol changed')
gate=dict(status='APPROVED_ACTUAL_FIXED_D1_DEV0_INTERNAL_ONLY',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    snapshot_path=str(snapshot),source_files=files,model_protocol_sha256=sha(protocol),worker_sha256=sha(ROOT/'worker_template.py'),
    dataset_sha256=sha(ROOT/'data/dataset.npz'),parent_prediction_sha256=sha(ROOT/'data/parents_w07/dev0/predictions.npz'),
    source_author='model-selected D1 protocol; root engineering execution',root_read_actual_sources=True,
    root_reexecuted_synthetic_worker_contracts=True,independent_review_sha256=sha(ROOT/'model_dream/D1_ACTUAL_ENTRY_READONLY_REVIEW.json'),
    entry_comment_only_correction='Reworded nonzero serialization comment to identify explicit synthetic perturbation, not observed learning state. Executable entry logic unchanged after independent review.',
    actual_train_targets_permitted=True,outer_targets_permitted=False,outer_scores_permitted=False,
    exact_arms=list(ARMS),per_worker_threads=1,memory_reserve_gib=5,cpu_reserve_cores=0,
    cold_synthetic_fixture_not_learning=True,formal_outer_dispatch_authorized=False,benefit_established=False)
if gate['dataset_sha256']!='bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841':raise ValueError('owned official dataset drift')
save(STORE/'D1_ACTUAL_WORKER_ROOT_REVIEW.json',gate)
save(ROOT/'reviews/D1_ACTUAL_WORKER_ROOT_REVIEW.json',gate)
queued=list(ARMS);active={};finished={}
def state():
    save(STORE/'ACTUAL_DISPATCH_STATE.json',dict(status='RUNNING' if queued or active else 'DRAINED',queued=queued,active=active,finished=finished,
        model_decision_protocol_sha256=sha(protocol),snapshot_id=sid,time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        outer_labels_used=False,other_AI_untouched=True))
    s=read(ROOT/'CURRENT_STATE.json');s['status']='ACTIVE_D1_THREE_ARM_ACTUAL_LEARNING' if queued or active else 'D1_ACTUAL_COMPLETED_PENDING_ROOT_FEEDBACK'
    s['D1'].update(actual_label_training_launched=True,actual_training_arms=list(active),queued_actual_arms=list(queued),completed_actual_arms=list(finished),
        actual_label_worker_pending=False,real_teacher_training_started=False,new_teacher_fit_needed=False)
    s['model_policy']['model_selected_actual_mechanism_execution_started']=True
    save(ROOT/'CURRENT_STATE.json',s)
state()
while queued or active:
    for arm,identity in list(active.items()):
        if not alive(identity):
            path=STORE/'actual_d1'/arm
            finished[arm]=dict(status='ACTUAL_ENGINEERING_COMPLETED_PENDING_ROOT_REVIEW' if (path/'ACTUAL_REPORT.json').exists() else 'ENGINEERING_FAILURE_OR_RESOURCE_DEFERRED',
                report=str(path/'ACTUAL_REPORT.json'),log=str(path/'PROCESS.log'))
            del active[arm]
    # Peak profile conservatively budgets 1.7GiB per current arm. Deduct
    # remaining reservations as well as observed process RSS before launch.
    free=psutil.virtual_memory().available/2**30
    reserve=sum(max(0.,1.7-psutil.Process(r['pid']).memory_info().rss/2**30) for r in active.values() if alive(r))
    if queued and free-reserve>=5+1.7 and psutil.cpu_percent(.2)/100*(psutil.cpu_count() or 1)<(psutil.cpu_count() or 1)-1:
        arm=queued.pop(0);folder=STORE/'actual_d1'/arm;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'PROCESS.json').exists() and alive(read(folder/'PROCESS.json')):raise RuntimeError('duplicate actual arm')
        if (folder/'ACTUAL_REPORT.json').exists():raise RuntimeError('actual arm already completed')
        cmd=[r'D:\python\python.exe','-X','utf8','-B',str(snapshot/'d1_actual_entry.py'),'--source',str(snapshot),'--arm',arm]
        log=open(folder/'PROCESS.log','ab',buffering=0)
        p=subprocess.Popen(cmd,cwd=snapshot,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        child=psutil.Process(p.pid);identity=dict(pid=p.pid,create_time=child.create_time(),exe=child.exe(),cmdline=child.cmdline(),arm=arm)
        active[arm]=identity;save(folder/'LAUNCH_IDENTITY.json',identity)
        print(json.dumps(dict(launched=arm,pid=p.pid,available_gib=free,remaining_reservations_gib=reserve)),flush=True)
    state()
    if active or queued:time.sleep(5)
record['status']='EXITED_DRAINED';record['finished']=finished;save(controller,record)
state()
