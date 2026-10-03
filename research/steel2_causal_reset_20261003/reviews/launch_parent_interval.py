"""Measured owned once-only pair; inspect any preexisting START rather than retry."""
from pathlib import Path
import datetime,hashlib,json,subprocess,sys
import psutil
R=Path(__file__).resolve().parents[1];H=R/'model_dream/frozen_parent_interval_cd1ee4848593/actual_engineering'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt=R/'runtime/parent_interval_ACTUAL_PROCESS.json'
if receipt.exists() or (H/'PAIR_START.json').exists() or list((H/'PRIVATE').glob('*/START.json')):raise RuntimeError('Existing launch evidence; inspect precise process, no duplicate fit')
g=json.loads((H/'ROOT_GATE.json').read_text(encoding='utf-8'))
if g['helper_sha256']!=sha(H/'run.py'):raise RuntimeError('Frozen helper drift')
free=psutil.virtual_memory().available/2**30;busy=psutil.cpu_percent(interval=.5)/100*psutil.cpu_count()
if free<5.9 or busy+1>min(20,psutil.cpu_count()-2):raise RuntimeError('Measured resources deferred '+repr((free,busy)))
cmd=[str(Path(sys.executable).resolve()),'-X','utf8','-B',str(H/'run.py'),'--pair'];out=(H/'PAIR_LAUNCH.log').open('x',encoding='utf-8')
child=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),cwd=R);p=psutil.Process(child.pid)
v=dict(status='LAUNCHED_ONE_MODEL_SELECTED_PARENT_INTERVAL_INTERNAL_PAIR',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=p.pid,create_time=p.create_time(),exe=p.exe(),cmdline=p.cmdline(),argv=cmd,source_sha256=sha(H.parent/'main.py'),helper_sha256=sha(H/'run.py'),gate_sha256=sha(H/'ROOT_GATE.json'),output_directory=str(H),prelaunch_available_gib=free,prelaunch_used_total_cores=busy,automatic_fit_retry=False,outer_labels_scored=False,official_gain_established=False)
with receipt.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
out.close();print(json.dumps(v,ensure_ascii=False))
