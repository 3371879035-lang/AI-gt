"""One root-reviewed paired internal run; source binding and duplicate guard."""
from pathlib import Path
import sys,os,json,hashlib,ast,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
import psutil
S=ROOT/'model_dream/open_frontier_B';E=S/'actual_engineering';H=E/'SOURCE/launch.py'
assert sha(S/'hodge_transport.py')=='f58669e87708b211cc62ed2f67ecb92fa21c5e2d5a332d9637580a9eae1f895d'
helpers={'SOURCE/common.py':'5da610bc27f2378e3ee7d69eaf8bf957436eeae80dc6d894c10eb71d92a5ce18','SOURCE/launch.py':'aca6d128207215a00a281658dcd4a20ed3c1e94ed52d1447024e89db1af8d723','SOURCE/worker.py':'5dc0822b0087b3156bb2e9c749f493ee29cb50b66c76458a7d2bebfefd39f921'}
assert all(sha(E/n)==h for n,h in helpers.items())
files=('hodge_transport.py','synthetic_contracts.py','numeric_contracts.py','SYNTHETIC_REPORT.json','NUMERIC_REPORT.json','PROPOSAL.json','HISTORY_BINDINGS.json')
for n in files:
    if n.endswith('.py'):ast.parse((S/n).read_text('utf8'))
assert len(read(S/'SYNTHETIC_REPORT.json')['checks'])==31 and all(read(S/'SYNTHETIC_REPORT.json')['checks'].values())
assert len(read(S/'NUMERIC_REPORT.json'))==4 and all(read(S/'NUMERIC_REPORT.json').values())
history=read(S/'HISTORY_BINDINGS.json')
assert all(sha(Path(v['path']))==v['sha256'] for v in history['bindings'])
gate=ROOT/'reviews/HODGE_POTENTIAL_SOURCE_ROOT_REVIEW.json'
put(gate,dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),source_files={n:sha(S/n) for n in files},actual_engineering_source_files=helpers,root_read_main_helper_tests_actual_history=True,actual_training_authorized=True,formal_training_authorized=False,outer_scored=False,budget=dict(fits=4,max_epochs=480),causal_question='Hard potential projection versus raw reciprocal field under identical median serving and learning. Prior cycles motivate but do not establish harmful causality.',history_scope='Bounded source and actual-result audit, not global novelty proof',candidate=False))
if (E/'LAUNCH_STARTED.json').exists():raise RuntimeError('Started run cannot be repeated')
command=[r'D:\python\python.exe','-X','utf8','-B',str(H)]
for q in psutil.process_iter(['cmdline']):
    try:
        if q.info['cmdline']==command:raise RuntimeError('Exact owned launcher already alive')
    except (psutil.NoSuchProcess,psutil.AccessDenied):pass
ram=psutil.virtual_memory().available/2**30;busy=psutil.cpu_percent(interval=1)/100*psutil.cpu_count()
record=ROOT/'runtime/hodge_potential_ACTUAL_PROCESS.json'
if ram<5.9 or busy+2>20:
    put(record,dict(status='DEFERRED_RESOURCE',time=now(),available_gib=ram,total_used_cpu_cores=busy));print(read(record));raise SystemExit
env=dict(os.environ)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[k]='1'
log=ROOT/'runtime/hodge_potential_ACTUAL_LOG.txt'
with log.open('w',encoding='utf8') as f:p=subprocess.Popen(command,cwd=str(H.parent),env=env,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
q=psutil.Process(p.pid);assert q.cmdline()==command
put(record,dict(status='ACTUAL_ENGINEERING_LAUNCHED_NOT_BENEFIT',time=now(),pid=q.pid,create_time=q.create_time(),exe=q.exe(),cmdline=q.cmdline(),helper_sha256=sha(H),source_gate_sha256=sha(gate),prelaunch_available_gib=ram,prelaunch_total_used_cpu_cores=busy,native_threads=1,outer_scored=False,log=str(log)))
print(json.dumps(read(record),ensure_ascii=False))
