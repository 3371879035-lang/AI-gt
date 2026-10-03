"""Record two completed root-reviewed pairs and honest next SOURCE status."""
from pathlib import Path
import json,datetime,hashlib
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
reviews={k:read(R/'reviews'/n) for k,n in [('physical_companion','PHYSICAL_COMPANION_ROOT_ENGINEERING_RESULT_REVIEW.json'),('parent_interval','PARENT_INTERVAL_ROOT_ENGINEERING_RESULT_REVIEW.json')]}
latest={}
for k,v in reviews.items():
 assert v['actual_fit_calls']==4 and v['complete_internal_pair'] and not v['outer_scored'] and not v['candidate_created']
 n={'physical_companion':'PHYSICAL_COMPANION','parent_interval':'PARENT_INTERVAL'}[k]+'_ROOT_ENGINEERING_RESULT_REVIEW.json'
 latest[k]=dict(status=v['status'],root_review='reviews/'+n,root_review_sha256=sha(R/'reviews'/n),actual_fit_calls=4,actual_passes=v['total_actual_passes'],optimizer_updates=v['total_optimizer_updates'],fresh_cold_states=v['actual_fresh_cold_receipts'],inner_metrics_min={a:x['selected_inner_mae_min'] for a,x in v['arms'].items()},disposition=v['disposition'],outer_scored=False,official_gain=False,candidate_created=False)
nextsource=[dict(agent='model_parallel_second',path='model_dream/after_physical_companion_progress',status='FIXED26_DEV1_SOURCE_WRAPPER_REVIEWED_RUNTIME_AND_DEV1_METADATA_PENDING',actual_fits=0,clock=26,clock_selected_on='exposed dev0 only; dev1 reused; no inner checkpoint search',profile='reviews/PHYSICAL_COMPANION_MEASURED_RESOURCE_PROFILE.json'),dict(agent='independent_model_parallel_frontier',status='AUTONOMOUS_NEW_MECHANISM_SOURCE_RESEARCH_AFTER_INTERVAL_FULL_FEEDBACK',actual_fits=0,root_preselects_mechanism=False)]
snap=read(R/'runtime/OPEN_FRONTIERS_SNAPSHOT.json')
for n in ('CURRENT_STATE.json','RESEARCH_PLAN.json'):
 v=read(R/n);v['time']=v['latest_update_utc']=now;v['latest_root_reviewed_internal_pairs']=latest
 v['current_autonomous_research']=dict(status='TWO_NEW_INTERNAL_PAIRS_ROOT_REVIEWED_NO_OFFICIAL_GAIN',pairs=latest)
 v['next_model_selected_research']=dict(status='MODEL_OWNED_REPLICATION_PLUS_DISTINCT_SOURCE_RESEARCH',proposals=nextsource)
 v['active_proposal_models']=['model_parallel_second','independent_model_parallel_frontier']
 v['actual_jobs_running_at_update']=sum(x.get('verified_launcher_alive',False) for x in snap['actual_engineering'].values())
 v['cpu_utilization_followup']=dict(total_cpu_cap=20,logical=22,memory_reserve_gib=5,measured_free_gib=snap['available_gib'],measured_all_machine_used_cores=snap['all_machine_used_cores'],new_actual_fit_calls=8,new_epochs=212,new_optimizer_updates=2006,actual_fit_arms_serialized_by_old_admission=True,measured_same_graph_fit_peaks_gib=[.5213737487792969,.5364227294921875],approved_new_same_graph_budget_gib=.9,unknown_graph_default_gib=1.4,new_helper_production_pending=True,frozen_old_sources_unchanged=True,no_claim_of_continuous_90percent_cpu=True,foreign_processes_untouched=True)
 v['submission_decision'].update(status='HOLD_FOR_CROSSPARTITION_VERIFIED_IMPROVEMENT_OR_QUALIFIED_INFORMATION_VALUE',user_reported_remaining_today=3,one_opportunity_reserved_for_other_codex=True,reason='Companion mechanism progress only one reused inner; interval tiny selected delta; neither outer or official evidence yet')
 put(R/n,v)
put(R/'runtime/ACTUAL_FAMILY_STATUS_OVERLAY.json',dict(time=now,formal_count=32,original_formal_dispatch_preserved=True,actual_latest=latest,source_tasks=nextsource,policy_reward_emitted=False))
marker='20261003_TWO_REAL_PAIRS_AND_MEASURED_PARALLEL_ADMISSION'
text=f'''\n{marker} ({now})\nPhysical-companion actual4fit112epoch1070update+224 diagnosticVJP, all8freshcold PASS. Shared4.946070min@26 vsdetached4.975587@5 andparent4.989936; common26 shared4.946070 vscontrol5.261168, actual sharedgradient nonzero; no outer/officialscore/candidate. Independent model chooses fixed26 dev1 replication, graph/optimizer/auxweight unchanged, SOURCE wrapper207dc134 reviewed, runtime and dev1-specific nestedmetadata gate pending. Do notrename dev0 ancestry4678 asdev1. Clock comes from exposeddev0, dev1 reused, no untouchedholdout claim.\nParent-interval actual4fit100epoch936update/all8freshcoldPASS; selected interval4.961353@14 vsnominal4.962405@4, tiny .001052min confoundedselectedclock. Actual objective reduces terminal meanabs slope.907914vs1.005138 but fitfalls/innerdeteriorates inboth,32stale stops. Fixed1percent notfromofficial/parentmovement. Fullfeedback to independent model for substantive different causaldecision, no radius/seed/clock sweep.\nCPU queue gap plus overlyconservative secondworker7.5GiB threshold caused serialized fitarms. Actual companion fitpeaks.521/.536GiB, rootapproved measured finite SAMEGRAPH .9GiB allowance boundtosource/rows/native1, unknown remains1.4; newhelper atomic pending+identity source/tests still gatepending. Pre5.9/runtime5GiB andtotal20/22unchanged; donotclaimconstantCPU90percent. Fitworkers mustexitbefore serial0fitcold; preserveallstates/failures, nofitretry. Futurecontroller v2 sourceonly isnotproductionruntime.\nOfficialgain/newscore remainsunknown, no newcandidate. User3tickets anotherCodex1reserved/HOLD. Allnewwritesonlythisroot, otherAI processes/supervision/Gituntouched. Prior SOURCE-only statuses for thetwo completedpairs areobsolete; exactcurrentmonitor/rootreviews prevail.\n'''
for n in ('SUPERVISOR.txt','HISTORY_DEFECTS_AND_RESEARCH_RESET.txt'):
 p=R/n
 if marker not in p.read_text(encoding='utf-8'):
  with p.open('a',encoding='utf-8') as f:f.write(text)
(R/'CURRENT_REPORT.txt').write_text('Two new actual internal pairs complete:8fits212epochs2006updates and16freshcoldstates. Companion shared4.946070 vsdetached4.975587/parent4.989936min, one reused inner mechanism progress; model selected fixed26 dev1 replication SOURCE with runtime/ancestry pending. Interval4.961353 vsnominal4.962405min tiny selectedclock-confounded difference, slope reduced butlateoverfit; new autonomous mechanism research. New measured .9GiB samegraph profile approved, oldsecond7.5 serialized fits; newatomic admission implementation pending, native1/total20of22/pre5.9/runtime5. No newouter/officialgain/candidate; user3tickets oneotherCodexreserved/HOLD.\n',encoding='utf-8')
print(json.dumps(dict(status='REVIEWED_REAL_PAIRS_STATE_UPDATED',newfits=8,epochs=212,updates=2006,newcold=16,next_actual_fits=0)))
