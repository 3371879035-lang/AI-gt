"""Metadata reconciliation only; no training or experiment-source mutation."""
from pathlib import Path
import json,hashlib,datetime
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text('utf-8-sig'))
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
t=datetime.datetime.now(datetime.timezone.utc).isoformat();p=R/'reviews/CONTROL12_ROOT_ENGINEERING_RESULT_REVIEW.json';v=read(p)
entry=dict(status=v['status'],root_review=str(p.relative_to(R)).replace('\\','/'),root_review_sha256=sha(p),worker_fit_calls=4,actual_passes=24,optimizer_updates=24,fresh_cold_states=8,outer_scored=False,official_gain=False,candidate_created=False,disposition=v['disposition'])
for name in ('CURRENT_STATE.json','RESEARCH_PLAN.json'):
 f=R/name;s=read(f);s['latest_update_utc']=t
 s.setdefault('latest_root_reviewed_internal_pairs',{})['control12']=entry
 if 'current_autonomous_research' in s:
  z=s['current_autonomous_research'];z.setdefault('pairs',{})['control12']=entry;z['status']='FIVE_RECENT_PAIRS_REVIEWED_TWO_NEW_MODEL_MECHANISMS_SOURCE_ONLY';z['totals']=dict(worker_fit_calls=20,actual_passes=428,optimizer_updates=3158,fresh_cold_states=40)
 s['next_model_selected_research']=dict(status='TWO_NEW_MECHANISMS_RUNTIME_PREPARATION_AND_PEER_REVIEW',proposals=[dict(model='physical_companion_independent_review',path='model_dream/after_companion_replication_feedback',status='METABALANCE_SCIENCE_PEER_PASS_FINITE_RUNTIME_PERSIST_ORDER_REPAIR_NOT_ACTUAL',actual_fits=0),dict(model='model_parallel_second',path='model_dream/iron_frontier_after_time_depth',status='IRON_PARENT_LATTICE_SOURCE_DONE_FINITE_RUNTIME_PREPARATION_PEER_REVIEW_NOT_ACTUAL',actual_fits=0)])
 s['actual_jobs_running_at_update']=0;s['generalization_root_cause']='Not solved. Singlepartition parent improvement failed fixedprefix reuseddev1 replication; do not infer immutable noise ceiling.';put(f,s)
text='Latest '+t+': control12 reuseddev1 fixedprefix complete,4originalworker calls/24updates/8freshcold. Inner4.7317712628 vsmatchedparent4.7113169554min, STOP fixedrecipe, no clock/seed/lr rescue. Five recentpairs20calls428epochs3158updates40freshstates complete, no candidate/officialgain. New MetaBalance scientificsource peerPASS, finitehelper persisting before assertions being repaired; new Iron conditionalparentlattice source ready/peerreview/runtime preparation. Both not actualfit yet. Monitor actual identity; prior source/progress paragraphs historical only.\n'
with (R/'SUPERVISOR.txt').open('a',encoding='utf-8') as f:f.write('\n'+text)
with (R/'HISTORY_DEFECTS_AND_RESEARCH_RESET.txt').open('a',encoding='utf-8') as f:f.write('\n'+text)
put(R/'reviews/CONTROL12_STATE_RECONCILIATION.json',dict(time=t,status='METADATA_UPDATED_NO_FIT',root_review_sha256=sha(p),official_gain=False))
print(json.dumps(dict(status='UPDATED_CURRENT_METADATA',time=t),ensure_ascii=False))
