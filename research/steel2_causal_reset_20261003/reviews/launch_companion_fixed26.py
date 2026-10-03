"""Once-only owned launch; precise identities, no automatic fit retry."""
from pathlib import Path
import json,hashlib,datetime,subprocess,sys,psutil
R=Path(__file__).resolve().parents[1];H=R/'model_dream/frozen_companion_fixed26_767640b47ce4/actual_engineering'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
receipt=R/'runtime/companion_fixed26_ACTUAL_PROCESS.json'
if receipt.exists() or (H/'PAIR_START.json').exists() or list((H/'PRIVATE').glob('*/START.json')):raise RuntimeError('Existing launch marker; no duplicate')
g=json.loads((H/'ROOT_GATE.json').read_text('utf-8'));assert g['helper_sha256']==sha(H/'run.py')
free=psutil.virtual_memory().available/2**30;busy=psutil.cpu_percent(interval=.5)/100*psutil.cpu_count()
if free<5.9 or busy+1>20:raise RuntimeError('Measured deferred admission '+repr((free,busy)))
cmd=[str(Path(sys.executable).resolve()),'-X','utf8','-B',str(H/'run.py'),'--pair'];log=(H/'PAIR_LAUNCH.log').open('x',encoding='utf-8');p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),cwd=R);q=psutil.Process(p.pid)
v=dict(status='LAUNCHED_ONE_FIXED26_DEV1_COMPANION_REPLICATION_PAIR',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=q.pid,create_time=q.create_time(),exe=q.exe(),cmdline=q.cmdline(),argv=cmd,source_sha256=sha(H.parent/'source.py'),wrapper_sha256=sha(H.parent/'main.py'),helper_sha256=sha(H/'run.py'),gate_sha256=sha(H/'ROOT_GATE.json'),output_directory=str(H),prelaunch_available_gib=free,prelaunch_used_cores=busy,outer_scored=False,automatic_fit_retry=False,new_official_gain=False)
with receipt.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,ensure_ascii=False)
log.close();print(json.dumps(v,ensure_ascii=False))
