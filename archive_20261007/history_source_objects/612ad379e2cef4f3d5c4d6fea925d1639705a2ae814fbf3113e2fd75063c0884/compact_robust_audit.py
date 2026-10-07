"""Public source/result digest index; detailed repeated traces remain local."""
from pathlib import Path
import hashlib
from controller import read, save

ROOT=Path(__file__).resolve().parent
HERE=ROOT/'line_mechanism/robust_interaction_gp'


def main():
    full_path=HERE/'HISTORY_AUDIT.json'
    digest=hashlib.sha256(full_path.read_bytes()).hexdigest()
    root_review=read(ROOT/'reviews/INTERACTION_OBSERVATION_ROOT_REVIEW.json')
    assert digest==root_review['robust_history_sha256']
    a=read(full_path)
    records=[dict(job_id=x['job_id'],fold=x['fold'],module=x['module'],
        source_hash=x['source_hash'],job=x['job'],result=x['result'],
        curves=x.get('curves'),status=x['status'],config=x['config'],
        local_metrics=x.get('metrics'),local_parent_delta=x.get('delta'))
        for x in a['steel2_records']]
    foreign=[]
    for x in a['steel1_completed_robust']:
        r=x['result_content']
        foreign.append(dict(job=x['job'],result=x['result'],config=x['config'],
            stage=r['stage'],fold=r['fold'],record_id=r['id'],
            local_metrics_present='metrics' in r,
            local_metrics=r.get('metrics'),delta_vs_its_matched_T2=r.get('delta_vs_T2'),
            not_pooled_with_this_protocol=True))
    save(HERE/'HISTORY_AUDIT_COMPACT.json',dict(
        status='ROOT_REVIEWED_SOURCE_AND_AGGREGATE_DIGEST_INDEX',
        local_detailed_history_sha256=digest,detailed_history_kept_local=True,
        full_stage_traces_in_this_file=False,
        completed_steel2_record_count=len(records),
        bound_foreign_record_count=len(foreign),binding_issues=a['binding_issues'],
        source_bindings=a['bound_frozen_sources'],completed_records=records,
        foreign_reference_records=foreign,
        no_raw_rows_labels_predictions_weights=True,
        root_review='reviews/INTERACTION_OBSERVATION_ROOT_REVIEW.json'))
    print(dict(full_local_bytes=full_path.stat().st_size,
        compact_bytes=(HERE/'HISTORY_AUDIT_COMPACT.json').stat().st_size,
        steel2=len(records),foreign_reference=len(foreign)))


if __name__=='__main__':main()
