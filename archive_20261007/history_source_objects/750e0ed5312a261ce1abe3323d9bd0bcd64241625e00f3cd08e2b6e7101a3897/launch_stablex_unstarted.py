"""Root one-time continuation of zero-launch resource deferral; no numerical import."""
from pathlib import Path
import json,hashlib,datetime,subprocess,sys,importlib.util
import psutil
R=Path(__file__).resolve().parents[1];H=R/'model_dream/frozen_stablex_0422a20bf38d/actual_engineering'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def put(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
deferral=read(R/'reviews/STABLE_X_ROOT_RESOURCE_DEFERRAL.json')
assert deferral['status']=='VALID_RESOURCE_DEFERRAL_ZERO_FITS_NOT_SCIENTIFIC_NEGATIVE' and deferral['actual_fits']==0
assert not (H/'PRIVATE').exists() and not (H/'ROOT_RESUME_UNSTARTED_GATE.json').exists()
report=read(H/'PAIR_REPORT.json');assert report['results']=={} and report['persisted_fit_reports']==[]
try:
    p=psutil.Process(report['identity']['pid'])
    assert abs(p.create_time()-report['identity']['create_time'])>1e-5,'Original controller still active'
except psutil.NoSuchProcess:pass
free=psutil.virtual_memory().available/2**30;busy=psutil.cpu_percent(interval=.3)/100*psutil.cpu_count()
if free<6.4 or busy+1>20:
    print(json.dumps(dict(status='DEFERRED_BEFORE_NEW_GATE_OR_LAUNCH',available_gib=free,busy_cores=busy,new_fits=0)))
    sys.exit(0)
helper=H/'ROOT_RESUME_UNSTARTED.py';review_path=R/'reviews/STABLE_X_ROOT_RESUME_UNSTARTED_REVIEW.json'
assert sha(helper)=='848030942620f64a9fa825ea720b59fe70e5d2ab577154504da458dc6acd30af'
assert sha(review_path)=='31d6d9703dbb4dd5f8355966f8acbf9b9d8b41393cf07f4486b9738eaa2ad0fd'
assert read(review_path)['resume_source_approved'] is True
spec=importlib.util.spec_from_file_location('_root_resume_contract',helper);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
contracts=m.source_contract();assert contracts['count']==32
time=datetime.datetime.now(datetime.timezone.utc).isoformat()
put(H/'ROOT_RESUME_UNSTARTED_GATE.json',dict(status='ROOT_APPROVED_EXACT_TWO_NEVER_LAUNCHED_ARMS',time=time,
    resume_helper_sha256=sha(helper),original_helper_sha256=m.ORIGINAL_HELPER,arms=list(m.ARMS),automatic_fit_retry=False,
    resource_profile=m.PROFILE,original_pair_bindings={name:sha(H/name) for name in ('PAIR_START.json','PAIR_REPORT.json')},
    review_path=str(review_path.relative_to(R)).replace('\\','/'),review_sha256=sha(review_path),
    root_deferral_review_sha256=sha(R/'reviews/STABLE_X_ROOT_RESOURCE_DEFERRAL.json'),
    root_read_complete_new_adapter=True,root_stdlib32_contracts_replayed=True,
    actual_source_gate_unchanged=True,no_previous_fits=True,live_prelaunch=dict(available_gib=free,busy_cores=busy)))
log=(H/'ROOT_RESUME_LAUNCH.log').open('x',encoding='utf-8')
command=[sys.executable,'-X','utf8','-B',str(helper),'--resume']
child=subprocess.Popen(command,cwd=R,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
p=psutil.Process(child.pid)
receipt=dict(status='RESUME_LAUNCHED_NOT_FIT_COMPLETE',time=time,pid=p.pid,create_time=p.create_time(),executable=p.exe(),
    cmdline=p.cmdline(),helper_sha256=sha(helper),root_resume_gate_sha256=sha(H/'ROOT_RESUME_UNSTARTED_GATE.json'),
    root_resource_deferral_review_sha256=sha(R/'reviews/STABLE_X_ROOT_RESOURCE_DEFERRAL.json'),automatic_fit_retry=False)
put(R/'runtime/STABLE_X_RESUME_ACTUAL_PROCESS.json',receipt);log.close();print(json.dumps(receipt,ensure_ascii=False))
