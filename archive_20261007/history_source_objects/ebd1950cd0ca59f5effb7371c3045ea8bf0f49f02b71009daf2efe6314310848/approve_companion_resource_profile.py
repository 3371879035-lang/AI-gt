"""Bind measured owned fit memory to one unchanged companion graph; no fits."""
import json, hashlib, datetime
from pathlib import Path
R=Path(__file__).resolve().parents[1]
H=R/'model_dream/frozen_physical_companion_76c9c22153a6/adapter'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
evidence={};measurements=[]
for arm in ('detached_companion','shared_companion'):
 p=H/'PRIVATE'/arm/'FIT_ONLY_REPORT.json';v=read(p)
 assert v['status']=='FITS_PERSISTED_COLD_NOT_ATTEMPTED' and v['peak_rss_gib']<.9
 assert v['resources']['minimum_free_gib']>=5
 evidence[str(p.relative_to(R)).replace('\\','/')]=sha(p)
 measurements.append(dict(arm=arm,peak_rss_gib=v['peak_rss_gib'],seconds=v['seconds']))
assert sha(H.parent/'source.py')=='7bf7ae2f2ef5db12611cf0f8a4f83891923f3c6c55fe06be18696db873de904a'
assert sha(H/'main.py')=='28deed47d36d0022e874a624e7ee317f2fa852705ee02ee06895bd0c81e58b68'
v=dict(status='ROOT_APPROVED_MEASURED_FINITE_SAME_GRAPH_RESOURCE_PROFILE',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='Unchanged companion graph/backend, canonical maximum1376fit rows, batch128, one native thread, fixed26 ownfit stages; no other graph and no simultaneous cold',graph_sha256=sha(H.parent/'source.py'),backend_sha256=sha(H/'main.py'),max_fit_rows=1376,batch_size=128,native_threads=1,worker_budget_gib=.9,unknown_graph_default_gib=1.4,preimport_minimum_gib=5.9,runtime_reserve_gib=5,total_logical_core_cap=20,max_initial_owned_workers=2,measured_fit_peak_rss=measurements,evidence_sha256=evidence,admission_contract={'atomic_owned_start_mutex':True,'unmaterialized_memory_gib':'For each verified live owned child: max(0, worker_budget_gib-current_RSS_gib); unlaunched reservations use full budget','new_worker_condition':'available_gib - outstanding_unmaterialized_memory_gib - .9 >=5 AND available_gib>=5.9 AND all_machine_busy_cores+outstanding_native_reservations+1<=20','pending_identity':'Bind PID/create/exe/exactcmd plus exclusive START; never accept PID alone or stale process','cold':'After all fit processes exit, serial zero-fit cold with same preimport/runtime limits','resource_failure':'Defer new start or stop only owned callback, preserve all persisted evidence; no fit retry'},limitations=['Two observed peaks are finite sampled evidence, not a guarantee of future peak or continuous memory reserve','Requires runtime periodic guards and truthful new fit outcomes','This approves profile semantics, not any unreviewed helper implementation'])
p=R/'reviews/PHYSICAL_COMPANION_MEASURED_RESOURCE_PROFILE.json';p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');print(json.dumps(dict(path=str(p),sha256=sha(p),measurements=measurements)))
