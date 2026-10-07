"""Launch once after exact gate/resource/process inspection, never restart a fit."""
from pathlib import Path
import datetime,hashlib,json,subprocess,sys
import psutil
R=Path(__file__).resolve().parents[1]
H=R/'model_dream/frozen_cross_moment_fccea6af28bc/adapter'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt=R/'runtime/cross_moment_ACTUAL_PROCESS.json'
if receipt.exists() or (H/'PAIR_START.json').exists() or list((H/'PRIVATE').glob('*/START.json')):
 raise RuntimeError('Prior launch evidence exists; inspect exact PID/create/exe/cmdline, do not repeat fitting')
if not (H/'ROOT_GATE.json').exists():raise RuntimeError('Final root gate missing')
free=psutil.virtual_memory().available/2**30
busy=psutil.cpu_percent(interval=.5)/100*psutil.cpu_count()
if free<5.9 or busy+1>min(20,psutil.cpu_count()-2):raise RuntimeError('Real resources deferred '+repr((free,busy)))
cmd=[str(Path(sys.executable).resolve()),'-X','utf8','-B',str(H/'run.py'),'--pair']
out=(H/'PAIR_LAUNCH.log').open('x',encoding='utf-8')
child=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),cwd=R)
q=psutil.Process(child.pid)
record=dict(status='LAUNCHED_ONE_MODEL_SELECTED_CROSS_MOMENT_INTERNAL_PAIR',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 pid=q.pid,create_time=q.create_time(),exe=q.exe(),cmdline=q.cmdline(),argv=cmd,
 source_sha256=sha(H.parent/'source.py'),helper_sha256=sha(H/'run.py'),gate_sha256=sha(H/'ROOT_GATE.json'),
 output_directory=str(H),prelaunch_available_gib=free,prelaunch_used_total_cores=busy,
 outer_labels_scored=False,automatic_fit_retry=False,official_gain_established=False)
with receipt.open('x',encoding='utf-8') as f:json.dump(record,f,ensure_ascii=False,indent=2)
out.close();print(json.dumps(record,ensure_ascii=False))
