"""Once-only root authorization-metadata repair before PAIR_START and zero fits."""
from pathlib import Path
import json,hashlib,datetime,shutil,psutil,importlib.util,sys,subprocess
R=Path(__file__).resolve().parents[1];H=R/'model_dream/frozen_iron_lattice_5375cf9802dc/actual_engineering';rec=R/'runtime/iron_lattice_ACTUAL_PROCESS.json';D=R/'reviews/iron_gate_prestart_failure_v1'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
if D.exists():raise RuntimeError('Repair attempt exists; no duplicate automaticlaunch')
old=read(rec)
try:
 q=psutil.Process(old['pid'])
 if abs(q.create_time()-old['create_time'])<1e-5:raise RuntimeError('Original launcher still live; do notchangegate')
 raise RuntimeError('PIDreused; identity uncertain, no repair')
except psutil.NoSuchProcess:pass
assert not (H/'PAIR_START.json').exists() and not list((H/'PRIVATE').glob('*/START.json')) and not list((H/'PRIVATE').glob('*/FIT_COMPLETE.json'))
assert sha(H/'run.py')=='5375cf9802dcf4fb59eeb3fa84f2e8eda8c4722d38300f204f3e24c3568ba366'
assert 'Missing parent/v3/diagnostic audit chain' in (H/'PAIR_LAUNCH.log').read_text('utf-8')
D.mkdir()
for src in [rec,H/'ROOT_GATE.json',H/'PAIR_LAUNCH.log',R/'reviews/IRON_LATTICE_ROOT_FREEZE_REVIEW.json']:shutil.copyfile(src,D/src.name)
gate=read(H/'ROOT_GATE.json')
for n in ['reviews/LATENT_POOL_RUNTIME_V3_INDEPENDENT_REVIEW.json','reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json','reviews/PARENT_INTERVAL_ROOT_ENGINEERING_RESULT_REVIEW.json']:gate['audit_bindings'][n]=sha(R/n)
gate['root_gate_revision']='V2_missing_prior_audit_bindings_added_before_any_start';gate['native_time_limit_scope']='HiGHS45secondoption, not independenthardwallclock'
put(H/'ROOT_GATE.json',gate)
spec=importlib.util.spec_from_file_location('_root_gate_preflight_no_numeric',H/'run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.gate()
t=datetime.datetime.now(datetime.timezone.utc).isoformat()
put(R/'reviews/IRON_GATE_PRESTART_REPAIR_ROOT_REVIEW.json',dict(status='ROOT_GATE_V2_PREFLIGHT_PASS_NO_PRIOR_FIT',time=t,first_error='Root launcher gate omitted3 existing required ancestral audit records; prior failurebeforePAIR_START/targetdecode/fit',old_gate_sha256=sha(D/'ROOT_GATE.json'),new_gate_sha256=sha(H/'ROOT_GATE.json'),helper_sha256=sha(H/'run.py'),scientific_source_unchanged=True,new_scientific_fits_in_repair=0,old_evidence_preserved=True,automatic_fit_retry=False))
free=psutil.virtual_memory().available/2**30;busy=psutil.cpu_percent(interval=.5)/100*psutil.cpu_count()
if free<6.4 or busy+1>20:raise RuntimeError('Repairedgate only; bounded launch resource deferred')
cmd=[str(Path(sys.executable).resolve()),'-X','utf8','-B',str(H/'run.py'),'--pair'];log=(H/'PAIR_LAUNCH_V2.log').open('x',encoding='utf-8');ch=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),cwd=R);q=psutil.Process(ch.pid)
v=dict(status='LAUNCHED_ONE_IRON_LATTICE_FINITE_INTERNAL_PAIR_AFTER_PREFIT_GATE_REPAIR',time=t,pid=q.pid,create_time=q.create_time(),exe=q.exe(),cmdline=q.cmdline(),argv=cmd,source_sha256=sha(H.parent/'main.py'),helper_sha256=sha(H/'run.py'),gate_sha256=sha(H/'ROOT_GATE.json'),output_directory=str(H),old_launch_receipt_preserved=str((D/rec.name).relative_to(R)),prelaunch_available_gib=free,prelaunch_used_cores=busy,outer_scored=False,automatic_fit_retry=False,new_official_gain=False)
put(rec,v);log.close();print(json.dumps(v,ensure_ascii=False))
