from pathlib import Path
import sys,ast,json,hashlib,os,psutil,subprocess
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1];S=R/'releases/information_candidate'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n','utf-8')
M=read(S/'SOURCE_MANIFEST.json');assert sha(S/'SOURCE_MANIFEST.json')=='198df860e1e7ba8190432b84c1c9a3686a11a9c3bd1aa8c3576a3d8a45a1f8c0'
assert all(sha(S/n)==h for n,h in M['files'].items()) and all(sha(Path(n))==h for n,h in M['external_bindings'].items())
for n in M['files']:
 if n.endswith('.py'):ast.parse((S/n).read_text('utf-8'))
K=Path(r'D:\AI+钢铁2\research\20261002_until22\user_requested_E235\MODEL_REPRODUCTION')
for manifest in ('E235_ARTIFACT_MANIFEST.json','PARAMETER_MANIFEST.json'):assert all(sha(K/n)==h for n,h in read(K/manifest).items())
P=read(S/'PREDECLARED_PROTOCOL.json');D=read(S/'MODEL_DECISION.json');assert P['fixed']['epochs']==11 and P['sole_intervention']['config.sharp_radius']=={'reference':.05,'candidate':0.0}
assert D['source_graph_ast_equal']=={'JointNetwork':True,'JointExperts':True}
G=S/'ROOT_EXECUTION_GATE.json'
write(G,dict(approved=True,time=datetime.now(timezone.utc).isoformat(),commands=['train','cold'],source_manifest_sha256=sha(S/'SOURCE_MANIFEST.json'),root_read_entire_training_science_and_optimizer_and_helper=True,root_read_full_refit_validator_and_reference_exporter=True,root_read_predeclared_protocol_and_same_clock_evidence=True,actual_full_fits_authorized=1,fixed_epochs=11,selected_by_official_receipt=False,full_weights_deployment_only=True,query_labels_prohibited=True,official_feedback_only_macro_diagnosis=True,no_automatic_upload=True,score_unknown=True,candidate_not_ready_until_cold_and_root_final_review=True,scope='Exactly E235 fullfit13 expert recipe with only radius0 versus .05; gradient evaluations differ intentionally; same update clock. One fixed V2 mechanism diagnostic, not broad root-cause identification.',old_directories_read_only=True,finite_reserve5GiB=True,preimport5p9GiB=True))
command=[r'D:\python\python.exe','-X','utf8','-B',str(S/'run_information_candidate.py'),'train']
assert not (S/'train_START.json').exists() and not (S/'TRAIN_LAUNCH_STARTED.json').exists() and not (S/'model.joblib').exists()
for p in psutil.process_iter(['cmdline']):
 try:
  if p.info['cmdline']==command:raise RuntimeError('Existing exact candidate fit')
 except (psutil.NoSuchProcess,psutil.AccessDenied):pass
ram=psutil.virtual_memory().available/2**30;busy=psutil.cpu_percent(interval=.5)/100*psutil.cpu_count();record=R/'runtime/information_candidate_ACTUAL_PROCESS.json'
if ram<5.9 or busy+2>20:
 write(record,dict(status='DEFERRED_RESOURCE',available_gib=ram,total_busy_cores=busy));print(record.read_text('utf-8'));raise SystemExit(0)
with (S/'TRAIN_LAUNCH_STARTED.json').open('x',encoding='utf-8') as f:json.dump(dict(command=command,gate_sha256=sha(G),manifest_sha256=sha(S/'SOURCE_MANIFEST.json'),native_threads=1),f)
env=dict(os.environ)
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[n]='1'
log=R/'runtime/information_candidate_ACTUAL_LOG.txt'
with log.open('w',encoding='utf-8') as output:p=subprocess.Popen(command,cwd=S,env=env,stdout=output,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
proc=psutil.Process(p.pid);assert proc.cmdline()==command
write(record,dict(status='ACTUAL_ONE_FULLFIT_LAUNCHED_SCORE_UNKNOWN',time=datetime.now(timezone.utc).isoformat(),pid=proc.pid,create_time=proc.create_time(),exe=proc.exe(),cmdline=proc.cmdline(),helper_sha256=sha(S/'run_information_candidate.py'),source_gate_sha256=sha(G),prelaunch_available_gib=ram,prelaunch_busy_cores=busy,native_threads=1,official_score=None,log=str(log)))
print(record.read_text('utf-8'))
