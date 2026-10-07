"""Reconcile verified experiment state and missed human deadline; zero fits."""
from pathlib import Path
import datetime,hashlib,json
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):
 t=p.with_suffix(p.suffix+'.partial');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');t.replace(p)
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
peer=R/'reviews/EPISODIC_DELEGATED_ACTUAL_REVIEW.json'
assert sha(peer)=='65ff8c4f108887b55494151811dc0cd2c02fe9ec8f882b126f424c2900d070b1'
summary=read(R/'reviews/EPISODIC_DELEGATED_ACTUAL_COMPACT.json')
assert summary['actual_fits']==4 and summary['updates']==112 and summary['training_VJP']==224 and summary['freshcold']==8
home=R/'model_dream/frozen_episodic_94131dfff7a6/actual_engineering'
representative={}
for arm in ('unadapted','adapted'):
 c=read(home/'PRIVATE'/arm/'CURVES.json')
 representative[arm]={stage:[v for v in rows if v['epoch'] in (0,12,rows[-1]['epoch'])] for stage,rows in c.items()}
review=dict(status='ROOT_ADOPTED_COMPLETE_DELEGATED_EVIDENCE_AND_REPRESENTATIVE_CURVES',time=now,
 delegated_review_sha256=sha(peer),summary=summary,representative_curves=representative,
 disposition='STOP fixed adaptation intervention. Independent proposer selected one locked12 reuseddev1 transfer check of the balanced-domain control; no clock/seed scan.',
 initial_parameter_hash_not_saved=True,outer_scored=False,official_gain=False,candidate_created=False,
 fullfit_source_only='releases/episodic_unadapted_fixed12_latest',deadline_missed=True)
put(R/'reviews/EPISODIC_ROOT_ENGINEERING_RESULT_REVIEW.json',review)
for name in ('CURRENT_STATE.json','RESEARCH_PLAN.json'):
 p=R/name;s=read(p);s['updated_utc']=now
 s.setdefault('latest_root_reviewed',{})['episodic']={k:v for k,v in review.items() if k!='representative_curves'}
 s['timed_candidate_delivery']={'status':'DEADLINE_MISSED_NO_NEW_PACKAGE','submission_checkpoint_beijing':'2026-10-04T00:00:00+08:00','new_fullfit_calls':0,'new_zip_created':False,'incident':'reviews/SUBMISSION_DEADLINE_MISS_20261004.json','old_IC01_not_latest':True}
 s['next_locked_replication']={'status':'LAUNCHED_SINGLE_FIXED12_REUSED_DEV1','receipt':'runtime/episodic_fixed12_ACTUAL_PROCESS.json','results_pending':True,'official_gain':False,'automatic_fit_retry':False}
 s['latest_fullfit_candidate']={'status':'SOURCE_ONLY_WAIT_TRANSFER_REVIEW','rootgate_exists':False,'package_exists':False,'source':'releases/episodic_unadapted_fixed12_latest/run.py'}
 s['recent_eight_pairs_accounting']={'worker_fit_calls':32,'optimizer_passes':644,'updates':4310,'solved_LPs':2,'freshcold_states':64,'scope':'Eight completed recent pairs only, not all history; excludes new pending replication'}
 put(p,s)
m=R/'reviews/monitor_open_frontiers.py';t=m.read_text('utf-8')
t=t.replace(" 'metabalance':('model_dream/frozen_metabalance_baf3cf927ab2/runtime_v2/PAIR_REPORT.json','reviews/METABALANCE_ROOT_ENGINEERING_RESULT_REVIEW.json')}"," 'metabalance':('model_dream/frozen_metabalance_baf3cf927ab2/runtime_v2/PAIR_REPORT.json','reviews/METABALANCE_ROOT_ENGINEERING_RESULT_REVIEW.json'),\n 'episodic':('model_dream/frozen_episodic_94131dfff7a6/actual_engineering/PAIR_REPORT.json','reviews/EPISODIC_ROOT_ENGINEERING_RESULT_REVIEW.json'),\n 'episodic_fixed12':('model_dream/frozen_episodic_fixed12_4c1e4625c7a9/actual_engineering/PAIR_REPORT.json','reviews/EPISODIC_FIXED12_ROOT_ENGINEERING_RESULT_REVIEW.json')}")
t=t.replace("'control12','iron_lattice','metabalance'):","'control12','iron_lattice','metabalance','episodic','episodic_fixed12'):")
t=t.replace("'metabalance':('raw_shared','metabalance_shared')}[name]","'metabalance':('raw_shared','metabalance_shared'),'episodic':('unadapted','adapted'),'episodic_fixed12':('parent0','unadapted12')}[name]")
t=t.replace("'metabalance':'ROOT_REVIEWED_COMPLETE_METABALANCE'}[name]","'metabalance':'ROOT_REVIEWED_COMPLETE_METABALANCE','episodic':'ROOT_REVIEWED_COMPLETE_EPISODIC','episodic_fixed12':'ROOT_REVIEWED_COMPLETE_LOCKED_EPISODIC12'}[name]")
compile(t,str(m),'exec');m.write_text(t,'utf-8')
with (R/'SUPERVISOR.txt').open('a',encoding='utf-8') as f:f.write('\nLatest '+now+': Human submission midnight deadline missed; root accountable, no newZIP/fullfit. OldIC01 is old, not latest. Episodic dev0 complete4fits112updates224VJP8cold, unadapted4.954190 vsparent4.989936, adapted4.955274 worse exactcontrol. One model-selected locked12 reuseddev1 check launched in frozen_episodic_fixed12_4c1e4625c7a9; no outerlabels/officialgain. Latestfullfit remainsSOURCE-only until transfer reviewed. Read SUBMISSION_DEADLINE_MISS_20261004.json and report only actual package readiness.\n')
print(json.dumps({'status':'STATE_AND_DEADLINE_RECONCILED_ZERO_FIT','root_review_sha256':sha(R/'reviews/EPISODIC_ROOT_ENGINEERING_RESULT_REVIEW.json'),'time':now}))
