"""Root metadata adoption only. No fitting, target decoding or process mutation."""
from pathlib import Path
import json,datetime,hashlib
R=Path(__file__).resolve().parents[1]
stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
coverage=read(R/'reviews/OFFICIAL_INPUT_COVERAGE_20261004.json')
write(R/'reviews/OFFICIAL_INPUT_COVERAGE_ROOT_REVIEW.json',dict(status='ROOT_READ_GUIDE_AND_ADOPTED_BOUNDED_COVERAGE',time=stamp,
    delegated_report_sha256=sha(R/'reviews/OFFICIAL_INPUT_COVERAGE_20261004.json'),
    root_read_actual_round2_guide=True,guide_sha256=sha(Path('D:/AI+钢铁/复赛_train/ROUND2_MIGRATION_GUIDE.txt')),
    current_dataset_version='synthetic_round2_v2',current_input_fields=22,absolute_time_mapping_available=False,
    finding='Original raw tables exist in initial-stage package; active V2 guide forbids assuming cross-version row correspondence. No omitted legitimate current time feature has been established.',
    root_did_not_redecode_training_or_test_arrays=True,ceiling_established=False))
pair=read(R/'model_dream/frozen_stablex_0422a20bf38d/actual_engineering/PAIR_REPORT.json')
assert pair['results']=={} and pair['persisted_fit_reports']==[]
write(R/'reviews/STABLE_X_ROOT_RESOURCE_DEFERRAL.json',dict(status='VALID_RESOURCE_DEFERRAL_ZERO_FITS_NOT_SCIENTIFIC_NEGATIVE',time=stamp,
    pair_report_sha256=sha(R/'model_dream/frozen_stablex_0422a20bf38d/actual_engineering/PAIR_REPORT.json'),
    launched_controller=48388,controller_naturally_exited=True,actual_fits=0,pending_arms=['uniform','decorrelated'],
    observed_controller_admission_gib=6.363277435302734,observed_busy_cores=1.276,
    required_unknown_worker_reserve_total_gib=6.4,
    reason='Scheduler requires runtime5GiB plus unknown1.4GiB, before reservation creation. No arm START or fit exists.',
    original_start_and_report_preserved=True,automatic_fit_retry=False,
    continuation='Only separately root-gated unstarted-arm adapter may proceed after source review and fresh resource admission; never erase original pair START or report. Before a later launch, inspect root deferral metadata and helper state together.'))
for filename in ('CURRENT_STATE.json','RESEARCH_PLAN.json'):
    p=R/filename;v=read(p)
    v['strategy_change_20261004']=dict(time=stamp,root_decision='reviews/ROOT_STRATEGY_CHANGE_20261004.json',
        parent_is_control_not_default_search_space=True,
        actual_input_coverage='reviews/OFFICIAL_INPUT_COVERAGE_ROOT_REVIEW.json',
        newest_independent_mechanism='Independent raw-Time fit-X graph diffusion label field; SOURCE being developed/history-audited, not training or a candidate',
        proposer_directory='model_dream/after_failed_transfer_causal_decision',
        remaining_decorrelation_pilot='Source/root gate passed; initial dispatch resource-deferred0fits. Unstarted-only resume source under review. No scientific feedback yet.',
        new_candidate=False,new_official_gain=False)
    write(p,v)
with (R/'SUPERVISOR.txt').open('a',encoding='utf-8') as f:
    f.write('\nLatest '+stamp+': User says negligible persistent gains justify strategy change without a ceiling proof. Parent becomes frozen absolute control/fallback, not default correction space. Read ROOT_STRATEGY_CHANGE_20261004 and OFFICIAL_INPUT_COVERAGE_ROOT_REVIEW. Actual V2 is22field synthetic sample-level/no time mapping; initial raw tables cannot be joined by IDs/similarity. Independent proposer now develops raw-Time graph-diffusion information path after actual history audit; SOURCE only, no fit/gain. StableX finalsource/currentseed reviewed/root gates/preflight pass but launcher48388 naturally resource-deferred0fits (free6.363<reserve5+unknown1.4). OriginalSTART/report unchanged, no PRIVATE. Any future resume requires independent unstarted-only adapter root gate and fresh resource; no erase/repeatfit. Native1/cap20/pre5.9/runtime5 unchanged; otherAI untouched. No newZIP/official96.52 claim.\n')
print(json.dumps(dict(status='METADATA_ADOPTED',time=stamp,actual_fits=0,new_official_gain=False)))
