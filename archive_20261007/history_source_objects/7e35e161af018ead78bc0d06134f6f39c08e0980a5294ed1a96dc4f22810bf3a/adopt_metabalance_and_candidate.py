"""Adopt independent complete evidence, no numerical import or model fit."""
from pathlib import Path
import json, hashlib, datetime, sys
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
dp=R/'reviews/METABALANCE_DELEGATED_ACTUAL_REVIEW.json';d=read(dp)
assert d['complete_pair'] and d['engineering_valid']
assert d['actual_counts']==dict(fits=4,passes=104,updates=1040,training_VJP=2080,extra_VJP=0)
assert len(d['cold8states'])==8 and all(x['sameorder_expected_same_fresh_filebytes_exact'] for x in d['cold8states'])
assert d['all_fit_complete_before_first_cold'] and not d['outer_scored'] and not d['official_gain']
for name,digest in d['evidence_bindings'].items():
    p=(R/name).resolve();assert p.is_relative_to(R.resolve()) and sha(p)==digest,name
H=R/'model_dream/frozen_metabalance_baf3cf927ab2/runtime_v2'
for arm in ('raw_shared','metabalance_shared'):
    home=H/'PRIVATE'/arm
    for stage,updates in (('selection',234),('refit',286)):
        dg=read(home/(stage+'_DIAGNOSTICS.json'))
        assert dg['optimizer_updates']==updates and dg['training_loss_vjps']==2*updates and dg['extra_gradient_probe_vjps']==0
        assert len(dg['gradient_composition_per_update'])==updates
        assert len(read(home/(stage+'_CURVES.json')))==27
        assert read(home/(stage+'_PERSISTED.json'))['result_validation']=='PASSED'
review=dict(status='ROOT_ADOPTED_DELEGATED_COMPLETE_METABALANCE_VALID_NEGATIVE',time=now(),
    delegated_review=dp.relative_to(R).as_posix(),delegated_sha256=sha(dp),root_exact_evidence_hash_checks=len(d['evidence_bindings']),
    root_counts_and_persistence_checked=True,independent_reviewer_read_all1040routes_and_curves=d['all_four_stages_full_curves_routes_EMA_read'],
    source_sha256=sha(H.parent/'main.py'),helper_sha256=sha(H/'run.py'),actual_counts=d['actual_counts'],
    matched_fixed26_inner_Time_min=d['matched_fixed26_inner_Time_min'],fresh_cold_states=8,
    all_fit_complete_before_first_cold=True,fit_timing=d['fit_timing'],resources=d['resources'],interpretation=d['interpretation'],
    disposition='STOP fixed MetaBalance gradient amplitude recipe; lower fit risk did not improve reuseddev1 prediction. No coefficient/lr/seed/clock rescue; no global family rejection.',
    outer_scored=False,official_gain=False,candidate_created=False)
rp=R/'reviews/METABALANCE_ROOT_ENGINEERING_RESULT_REVIEW.json';put(rp,review)
put(R/'reviews/METABALANCE_PUBLIC_COMPACT.json',review)
candidatep=R/'reviews/CANDIDATE_READINESS_DELEGATED_REVIEW.json';candidate=read(candidatep)
assert not candidate['new_proven_stronger_candidate'] and candidate['package_integrity_approved']
assert sha(Path(candidate['concise_chinese_txt']))==candidate['txt_sha256']
assert sha(Path(candidate['evidence_audit']))==candidate['evidence_audit_sha256']
zip_path=R/'releases/information_candidate/package/求放过_bf_tap_predict_round2.zip'
assert sha(zip_path)=='b8d97db6e1da47554316da10b18873ad8ed2b1f9a9080612f605ff3058993679'
put(R/'reviews/CANDIDATE_DELEGATION_ROOT_ADOPTION.json',dict(status='ROOT_ADOPTED_SUBAGENT_PACKAGE_AUDIT_MANUAL_IC01_READY_SCORE_UNKNOWN',time=now(),
    delegated_review_sha256=sha(candidatep),package=str(zip_path),zip_sha256=sha(zip_path),package_bytes=zip_path.stat().st_size,
    reference_user_reported_score=96.5136,IC01_official_score=None,demonstrated_new_score_gain=False,new_fit_for_this_delivery=False,
    original_fullfit_and_cold_ready=True,sole_SAM_intervention=True,actual_content_dedup=42,unknown_history=2,auto_submit=False))
entry=dict(status=review['status'],root_review=rp.relative_to(R).as_posix(),root_review_sha256=sha(rp),
    worker_fit_calls=4,actual_passes=104,optimizer_updates=1040,training_VJP=2080,extra_VJP=0,fresh_cold_states=8,
    outer_scored=False,official_gain=False,candidate_created=False,disposition=review['disposition'])
lp=R/'ENGINEERING_REVIEW_LEDGER.jsonl';event=dict(id='MODEL_METABALANCE_COMPLETE_INTERNAL_PAIR',time=now(),
    family='MODEL_META_BALANCE_SHARED_GRADIENT',root_review=entry['root_review'],root_review_sha256=sha(rp),
    scope='internal finite pair, not formal outer reward',numeric_family_reward=False,disposition=review['disposition'])
if not lp.exists() or event['id'] not in lp.read_text('utf-8'):
    with lp.open('a',encoding='utf-8') as out:out.write(json.dumps(event,ensure_ascii=False)+'\n')
for name in ('CURRENT_STATE.json','RESEARCH_PLAN.json'):
    path=R/name;s=read(path);s['latest_update_utc']=now();s.setdefault('latest_root_reviewed_internal_pairs',{})['metabalance']=entry
    s['actual_jobs_running_at_update']=0
    s['next_model_selected_research']=dict(status='TWO_MODEL_SELECTED_SCIENTIFIC_SOURCES_READY_RUNTIME_AND_NECESSARY_TENSOR_GATES',
        proposals=[dict(path='model_dream/after_iron_lattice_feedback',mechanism='fit-only firstorder episodic heldspout parameter adaptation',main_sha256='10e820fee7b81ddab3526af0e5c9e3c3aa75493dd07e7481fa6814813389c213',status='SOURCE_READY_NO_OFFICIALFIT'),
                   dict(path='model_dream/after_candidate_and_gradient_feedback',mechanism='fit-X-only nonlinear decorrelation sample weighting',status='CORE_SOURCE_READY_FINAL_BINDING_PENDING_NO_OFFICIALFIT')])
    s['candidate_preparation_delegated_to']='physical_companion_independent_review'
    s['timed_candidate_delivery']=dict(package=str(zip_path),status='READY_MANUAL_IC01_INFORMATION_TICKET_SCORE_UNKNOWN',new_fit=False,
        submission_by_user_only=True,previously_prepared_package=True)
    if 'current_autonomous_research' in s:
        s['current_autonomous_research']['status']='SEVEN_RECENT_PAIRS_REVIEWED_TWO_NEW_MODEL_SELECTED_SOURCES'
        s['current_autonomous_research']['totals']=dict(worker_fit_calls=28,optimizer_passes=532,optimizer_updates=4198,actual_LPs=2,fresh_cold_states=56,scope='recent execution accounting only, not effect strength or total historical training')
    s['execution_policy']='reviews/EXECUTION_THROUGHPUT_POLICY.json';put(path,s)
text=('Latest '+now()+': MetaBalance actual fourcalls104passes1040updates2080trainingVJP0extra/eightcold complete independently and root-bound, fixed26dev1 raw4.728771742/balanced4.750744738/parent4.711316955min, fixedrecipeSTOP. '
    'fit risk and per-tensor EMA engaged, no candidate/officialgain. Two autonomous proposers selected new episodic adaptation and X-only feature decorrelation science, SOURCE ready not officialtraining. '
    'User ten-minute deliverable adopted delegated IC01 originalreadyZIP b8d97..., scoreunknown sole SAM intervention; no new fit or automaticupload. '
    'Time policy now core-science-first/cacheboundancestors/reusefinite runtime/parallelcandidate+nextsource; no proven90percent or speedupclaim. Formal32done0failed distinct from28recent calls; otherAI untouched.\n')
for name in ('SUPERVISOR.txt','HISTORY_DEFECTS_AND_RESEARCH_RESET.txt'):
    with (R/name).open('a',encoding='utf-8') as out:out.write('\n'+text)
sys.path.insert(0,str(R/'reviews'));import monitor_open_frontiers
snap=monitor_open_frontiers.snapshot()
print(json.dumps(dict(status=review['status'],review_sha256=sha(rp),candidate_package=str(zip_path),zip_sha256=sha(zip_path),
    package_bytes=zip_path.stat().st_size,metabalance=snap['actual_engineering']['metabalance']['status']),ensure_ascii=False))
