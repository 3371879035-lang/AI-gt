"""One hidden owned launcher, duplicate-proof identities; no numeric fit here."""
from pathlib import Path
import json,sys,subprocess,hashlib,datetime,os
import psutil
R=Path(__file__).resolve().parents[1]
H=R/'model_dream/frozen_latent_pool_4625761bb856/adapter'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if not (H/'ROOT_GATE.json').exists(): raise RuntimeError('Final root gate missing')
receipt=R/'runtime/latent_pool_ACTUAL_PROCESS.json'
if receipt.exists() or (H/'PAIR_START.json').exists() or list((H/'PRIVATE').glob('*/START.json')): raise RuntimeError('Prior launch evidence exists; verify process before any recovery')
free=psutil.virtual_memory().available/2**30
busy=psutil.cpu_percent(interval=.5)/100*psutil.cpu_count()
if free<7.1 or busy+1>20: raise RuntimeError('Measured launch deferred: '+repr((free,busy)))
cmd=[str(Path(sys.executable).resolve()),'-X','utf8','-B',str(H/'run.py'),'--pair']
out=(H/'PAIR_LAUNCH.log').open('x',encoding='utf-8')
child=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),cwd=R)
q=psutil.Process(child.pid)
record=dict(status='LAUNCHED_ONE_FIXED_INTERNAL_PAIR',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 pid=q.pid,create_time=q.create_time(),exe=q.exe(),cmdline=q.cmdline(),argv=cmd,
 helper_sha256=sha(H/'run.py'),source_sha256=sha(H.parent/'source.py'),gate_sha256=sha(H/'ROOT_GATE.json'),
 output_directory=str(H),prelaunch_free_gib=free,prelaunch_total_used_cores=busy,
 outer_labels_scored=False,official_gain_established=False,automatic_fit_retry=False)
with receipt.open('x',encoding='utf-8') as f: json.dump(record,f,ensure_ascii=False,indent=2)
out.close();print(json.dumps(record,ensure_ascii=False))
