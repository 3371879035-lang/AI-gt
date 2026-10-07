"""Root acceptance and unique independent freeze; never launches a driver."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,importlib.util,json,sys
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
assert not any((ROOT/n).exists() for n in ('SESSION.json','STATE.json','snapshot','DRIVER.json','ROOT_FREEZE_GATE.json'))
sys.path.insert(0,str(ROOT))
import prepare,adapter
manifest=prepare.source_manifest()
assert manifest['adapter.py']=='80e9e7746bf6285a9a4612e8cfa0c927ffb267b69795408bd9f15af762a9f84d'
assert manifest['model.py']=='1eeb8f7d7d6b6eaa179af0ca5321238c22f70c4428194f109d8534777d0b2e35'
ind=read(ROOT/'SOURCE_INDEPENDENT_REVIEW.json')
assert ind['passed'] and not ind['source_semantic_blockers']
assert ind['reviewed_source_hashes']==manifest
tests=read(ROOT/'MODEL_TESTS.json');protocol=read(ROOT/'PROTOCOL_TESTS.json');cost=read(ROOT/'ACTUAL_FIT_COST_GATE.json')
assert tests['passed'] and tests['count']==19 and not tests['official_data_read'] and not tests['query_labels_read']
assert protocol['passed'] and protocol['source_hashes']==manifest and protocol['checks_count']==9
assert protocol['total_optimizer_updates']==1 and protocol['synthetic_parent_fixture_RNC_updates']==1 and protocol['warm_worker_optimizer_updates']==0
assert not protocol['official_FIT_opened'] and not protocol['actual_query_truth_opened']
assert cost['passed'] and len(cost['records'])==6 and cost['optimizer_updates_engineering_only']==12
assert not cost['query_labels_read'] and not cost['owninner_or_outer_metrics_computed'] and cost['parent_sources_models_checkpoints_unchanged']
assert cost['configs']==adapter.configs()
for gate in (tests,cost):
    for name,h in gate['source_hashes'].items():assert sha(ROOT/name)==h
proposal=read(ROOT/'PROPOSAL.json')
assert [g['encoder_step'] for g in proposal['geometries']]==[20480,16384,1280]
for g in proposal['geometries']:
    records=[r for r in cost['records'] if r['fold']==g['fold']]
    assert len(records)==2 and {r['cfgid'] for r in records}=={'W_sampled96','W_all_fit_minus_Q32'}
    for r in records:
        assert r['base_RNC_step']==g['encoder_step'] and r['source_RESULT_sha256']==g['source_RESULT_sha256']
        assert r['parent_checkpoint_sha256']==g['checkpoint_sha256'] and r['data_sha256']==g['data_sha256']
        assert r['point0_prediction_byteexact'] and r['full_support_gradients_not_detached'] and not r['query_labels_read']
        assert r['final_actual_AdamW_steps']['min']==r['final_actual_AdamW_steps']['max']==g['encoder_step']+2
    assert records[0]['query_ID_schedule']==records[1]['query_ID_schedule'] and records[0]['final_rng_tree_sha256']==records[1]['final_rng_tree_sha256']
full_cost=[r['seconds_per_update'] for r in cost['records'] if r['cfgid']=='W_all_fit_minus_Q32']
assert max(full_cost)<.3 # The measured bound is an admission decision, not a model hyperparameter.
prepare.actual_metadata_gate(proposal) # All12 actual controls and physical5-key roles, no truth values.
acceptance=dict(passed=True,reviewer='root',reviewed_utc=datetime.now(timezone.utc).isoformat(),
    sources=manifest,proposal_sha256=sha(ROOT/'PROPOSAL.json'),
    evidence_sha256={n:sha(ROOT/n) for n in ['MODEL_TESTS.json','ACTUAL_FIT_COST_GATE.json','PROTOCOL_TESTS.json','SOURCE_INDEPENDENT_REVIEW.json','ENGINE_READY_NOT_FROZEN.json']},
    accepted_chains=6,experimental_risks=2,base_RNC_steps=[20480,16384,1280],additional_MAE_administrative_cap=8192,
    minimum_warm_observation_steps=1024,max_local_workers=6,max_task_workers=14,threads_per_worker=1,
    deadline_beijing='2026-10-03T11:00:00+08:00',full_support_seconds_per_update=full_cost,
    full_support_minimal_update_time_estimate_seconds=[x*8192 for x in full_cost],
    timing_is_short_gate_not_long_throughput_guarantee=True,matched_update_count_not_equal_compute=True,
    mathematical_review='Same original-unit normalized MAE/literal value decoder. Whole32FIT-query group excluded. Full support current keys retain gradients. Warm parameters/AdamW/RNG preserved; strict later resume. Same permutation and Q32 paired; support risk role alone changes.',
    no_parameter_seed_width_temperature_ridge_sweep=True,known_mechanism_deepening_not_new_algorithm=True,
    original_RNC_not_restarted=True,actual_new_training_started=False,own_inner_external_only=True,
    source_gate_is_not_effectiveness_evidence=True,full_DreamRSI_RRSI_or_TabPFN_replication_claimed=False,
    original689_outer_official_reward=False)
save(ROOT/'ROOT_PRE_FREEZE_ACCEPTANCE.json',acceptance)
session=prepare.prepare(additional_cap=8192,max_workers=6)
assert len(read(ROOT/'STATE.json')['jobs'])==6
assert all(sha(Path(session['snapshot'])/name)==h for name,h in session['sources'].items())
save(ROOT/'ROOT_FREEZE_GATE.json',dict(**acceptance,SESSION_sha256=sha(ROOT/'SESSION.json'),
    frozen_sources=session['sources'],source_frozen=True,
    unique_native_hidden_launch_authorized=True))
print(json.dumps(dict(passed=True,frozen=True,SESSION_sha256=sha(ROOT/'SESSION.json'),
    ROOT_FREEZE_GATE_sha256=sha(ROOT/'ROOT_FREEZE_GATE.json'),additional_cap=8192,chains=6,training_started=False)))
