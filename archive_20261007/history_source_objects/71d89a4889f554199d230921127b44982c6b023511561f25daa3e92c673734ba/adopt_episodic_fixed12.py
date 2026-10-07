"""Zero-fit adoption of complete failed transfer; preserve source and model bytes."""
from pathlib import Path
import json,hashlib,datetime
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):
 t=p.with_suffix(p.suffix+'.partial');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');t.replace(p)
peer=R/'reviews/EPISODIC_FIXED12_DELEGATED_ACTUAL_REVIEW.json'
assert sha(peer)=='d9b7ecf0089b4cdd600ae03599423cf0b50125febbd5827a158fcd6354adb53d'
s=read(R/'reviews/EPISODIC_FIXED12_DELEGATED_ACTUAL_COMPACT.json')
assert s['originalworker_fitcalls']==4 and s['optimizer_updates']==24 and s['freshcold']==8 and not s['failures'] and s['delta_min']>0
home=R/'model_dream/frozen_episodic_fixed12_4c1e4625c7a9/actual_engineering'
bookends={}
for arm in ('parent0','unadapted12'):
 c=read(home/'PRIVATE'/arm/'CURVES.json');bookends[arm]={k:[rows[0],rows[-1]] for k,rows in c.items()}
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
v=dict(status='ROOT_ADOPTED_COMPLETE_FIXED12_VALID_NEGATIVE_NO_CANDIDATE',time=now,delegated_review_sha256=sha(peer),summary=s,root_read_bookends=bookends,
 disposition='STOP fixed balanced-domain unadapted12 recipe after failed reuseddev1 transfer; no seed/lr/clock rescue.',candidate_fullfit_authorized=False,outer_scored=False,official_gain=False)
put(R/'reviews/EPISODIC_FIXED12_ROOT_ENGINEERING_RESULT_REVIEW.json',v)
put(R/'releases/episodic_unadapted_fixed12_latest/TRANSFER_HOLD.json',dict(status='NO_CANDIDATE_AFTER_FAILED_TRANSFER',time=now,fullfit_calls=0,zip_created=False,reason='Dev0 improvement did not transfer to reuseddev1. Source remains preserved; no execution gate granted.',root_review_sha256=sha(R/'reviews/EPISODIC_FIXED12_ROOT_ENGINEERING_RESULT_REVIEW.json')))
for name in ('CURRENT_STATE.json','RESEARCH_PLAN.json'):
 p=R/name;state=read(p);state['updated_utc']=now;state.setdefault('latest_root_reviewed',{})['episodic_fixed12']=v
 state['next_locked_replication']={'status':'COMPLETED_ROOT_REVIEWED_VALID_NEGATIVE','results_pending':False,'candidate_qualified':False,'root_review':'reviews/EPISODIC_FIXED12_ROOT_ENGINEERING_RESULT_REVIEW.json'}
 state['latest_fullfit_candidate']={'status':'HOLD_FAILED_TRANSFER_ZERO_FULLFIT_NO_ZIP','source':'releases/episodic_unadapted_fixed12_latest/run.py','hold':'releases/episodic_unadapted_fixed12_latest/TRANSFER_HOLD.json'}
 state['recent_nine_pairs_accounting']={'worker_fit_calls':36,'optimizer_passes':668,'updates':4334,'solved_LPs':2,'freshcold_states':72,'scope':'Nine recent completed pairs; not a performance claim or all history.'}
 put(p,state)
with (R/'SUPERVISOR.txt').open('a',encoding='utf-8') as f:f.write('\nLatest '+now+': Locked12 reuseddev1 complete4calls24updates48VJP8cold. Parent4.711316955 vsunadapted12 4.733348561min, fit improved but inner worsened. Root adopted validnegative. Current fixedrecipeSTOP; newestfullfit source HOLD0fits/noZIP. Independent model receives fullfeedback to choose a causal mechanism/action, no parameter rescue; throughput read-only timestamp audit active. User midnight submission opportunity lost remains root accountability.\n')
print(json.dumps({'status':v['status'],'review_sha256':sha(R/'reviews/EPISODIC_FIXED12_ROOT_ENGINEERING_RESULT_REVIEW.json')}))
