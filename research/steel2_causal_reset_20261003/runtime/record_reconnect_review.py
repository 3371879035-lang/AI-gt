"""Record completed-control evidence without rewarding a partial family."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runner import read,put,sha,snapshot

def main():
    now=datetime.now(timezone.utc).isoformat()
    folder=ROOT/'model_execution/actual_d1/frozen_body'
    report_path=folder/'ACTUAL_REPORT.json'; report=read(report_path)
    gate_path=ROOT/'model_execution/D1_ACTUAL_WORKER_ROOT_REVIEW.json'; gate=read(gate_path)
    source=Path(gate['snapshot_path'])
    for name,bound in gate['source_files'].items():
        assert sha(source/name)==bound==report['source_files'][name],name
    assert report['protocol_sha256']==gate['model_protocol_sha256']
    assert report['dataset_sha256']==gate['dataset_sha256']
    assert not report['outer_targets_decoded'] and not report['outer_scored']
    assert report['arm']=='frozen_body'
    certificate=report['selection_curves'][0]['certificate']
    assert certificate['converged']
    for lhs,rhs in [('primal_l2','primal_tolerance'),('dual_l2','dual_tolerance'),
                    ('stationarity_beta_l2','stationarity_beta_tolerance'),('stationarity_z_linf','stationarity_z_tolerance')]:
        assert certificate[lhs]<=certificate[rhs],lhs
    cold=read(folder/'selected_refit_COLD_REPORT.json')
    assert cold==report['cold'] and sha(Path(cold['model_path']))==cold['model_sha256']
    for mode in ('same_process','fresh_process'):
        assert cold[mode]['bitwise_equal'] and cold[mode]['max_abs_by_target']==[0.,0.]
    fixture=read(folder/'nonzero_serialization_fixture_COLD_REPORT.json')
    assert fixture==report['extra_nonzero_serialization_fixture']
    assert sha(Path(fixture['model_path']))==fixture['model_sha256']
    inner={c['selection_candidate']:c['innerB_Time_MAE'] for c in report['selection_curves'] if 'selection_candidate' in c}
    assert report['selected_settings']['selectedcandidate_kind']=='zero' and inner['zero']<inner['head_only']
    review=dict(status='ROOT_REVIEWED_PARTIAL_ENGINEERING_CONTROL_ONLY',time=now,arm='frozen_body',
        actual_report_sha256=sha(report_path),root_engineering_gate_sha256=sha(gate_path),
        source_files=gate['source_files'],model_protocol_sha256=report['protocol_sha256'],
        dataset_sha256=report['dataset_sha256'],selected_settings=report['selected_settings'],
        innerB_Time_MAE_minutes=inner,solver_certificate=certificate,
        selection_diagnostics=report['selection_diagnostics'],refit_diagnostics=report['refit_diagnostics'],
        selected_model_sha256=cold['model_sha256'],independent_cold_report_sha256=sha(folder/'selected_refit_COLD_REPORT.json'),
        cold_same_process_bitwise=True,cold_fresh_process_bitwise=True,
        nonzero_fixture_sha256=fixture['model_sha256'],nonzero_fixture_is_learned_state=False,
        elapsed_seconds=report['seconds'],resources=report['resources'],
        evidence_valid=True,family_feedback_ready=False,policy_reward_emitted=False,
        pending_learning_arms=['full_implicit_body','stopped_head_body'],outer_labels_scored=False,
        candidate_package_created=False,scientific_benefit_established=False,
        root_reason='Frozen control selects the original zero correction. It validates the control and cold loading; it cannot determine the still-running BODY mechanism outcome.',
        independently_readonly_checked=True)
    put(ROOT/'reviews/D1_frozen_body_ROOT_REVIEW.json',review)
    ledger_path=ROOT/'model_execution/ENGINEERING_REVIEW_LEDGER.json'
    ledger=read(ledger_path,[])
    entry=dict(event_id='D1_frozen_body_partial_engineering',arm='frozen_body',actual_report_sha256=sha(report_path),
        root_review_sha256=sha(ROOT/'reviews/D1_frozen_body_ROOT_REVIEW.json'),family_complete=False,policy_reward_emitted=False,time=now)
    ledger=[e for e in ledger if e.get('event_id')!=entry['event_id']]+[entry]
    put(ledger_path,ledger)
    metadata=Path(r'D:\AI+钢铁\复赛_train')
    unit_sources={name:sha(metadata/name) for name in ('dictionary.json','ROUND2_MIGRATION_GUIDE.txt')}
    put(ROOT/'reviews/TARGET_UNIT_METADATA_CORRECTION.json',dict(status='DISPLAY_METADATA_CORRECTION_ONLY',time=now,
        supplied_source_hashes=unit_sources,tap_iron_native_unit='t',tap_time_len_native_unit='min',
        current_numeric_targets_rescaled=False,training_source_changed=False,metric_values_changed=False,
        prior_seconds_or_kg_labels_in_human_reports='Incorrect display labels for native target errors; use minutes and tonnes in new reports.',
        compute_elapsed_time_unit='seconds',historical_reports_preserved=True,
        frozen_report_sha256=sha(report_path)))
    live=snapshot(); actual=live['model_selected_actual']
    state=read(ROOT/'CURRENT_STATE.json',{});state.update(time=now,status='ACTIVE_MODEL_SELECTED_D1_INTERNAL_LEARNING',
        actual_controller_alive=actual['controller_alive'],actual_counts=actual['counts'],
        actual_completion_scope=actual['completion_scope'],frozen_control_reviewed=True,
        actual_scientific_benefit_established=False,new_candidate_packages=0)
    state['D1'].update(actual_training_arms=[name for name,a in actual['arms'].items() if a['status']=='running'],
        queued_actual_arms=actual['queued'],completed_actual_arms=[name for name,a in actual['arms'].items() if a['status']=='completed'],
        family_feedback_pending=True,frozen_control_review='reviews/D1_frozen_body_ROOT_REVIEW.json')
    state['target_units']=dict(tap_iron='t',tap_time_len='min',numeric_scale_changed=False)
    state['fresh_data_binding']='reviews/FRESH_OFFICIAL_DATA_BINDING_20261003.json'
    put(ROOT/'CURRENT_STATE.json',state)
    print(json.dumps(dict(status=review['status'],actual_counts=actual['counts'],
        report_sha256=sha(report_path),review_sha256=sha(ROOT/'reviews/D1_frozen_body_ROOT_REVIEW.json'),
        all_frozen_source_hashes_verified=True,family_feedback_ready=False),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
