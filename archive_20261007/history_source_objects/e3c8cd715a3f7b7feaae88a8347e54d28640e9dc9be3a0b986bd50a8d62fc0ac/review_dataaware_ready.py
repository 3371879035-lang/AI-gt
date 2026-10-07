"""Root review of independent compound architecture and aggregate GPU handoff."""
from pathlib import Path
from datetime import datetime, timezone
import json, hashlib
from record_followup_root_review import verify_bindings

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text('utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n','utf-8')

def main():
    d=ROOT/'line_mechanism/independent_dataaware';r=read(d/'READY_FOR_ROOT_REVIEW.json')
    assert r['status']=='SOURCE_READY_MECHANISM_TESTED_ACTUAL_BOUNDED_WORKER_COLD_VERIFIED_PENDING_ROOT_REVIEW'
    checked=verify_bindings(r)
    for n,h in r['source_files'].items():assert sha(d/n)==h
    assert sha(d/'worker_template.py')==sha(ROOT/'worker_template.py')
    assert r['module_sha256']==sha(d/r['module'])
    t=read(d/'MECHANISM_TEST_REPORT.json');assert t['status']=='PASS' and t['run']==7 and t['failures']==t['errors']==0
    h=read(d/'HISTORY_COVERAGE.json');history_checked=verify_bindings(h)
    assert len(h['historical_completed_jobs'])==15 and len(h['scanned_model_sources'])==107
    assert not h['exhaustive_history_claim'] and not h['new_scientific_benefit_known']
    for x in h['historical_completed_jobs']:assert read(x['result']['path'])['status']=='completed'
    s=read(d/'LIVE_TRAINING_SMOKE.json');smoke_checked=verify_bindings(s)
    assert s['status']=='PASS' and s['actual_worker'] and s['worker_copy_identical_to_root']
    assert s['independent_process_cold_load'] and s['epoch0_fallback_legal'] and len(s['records'])==4
    compact=[]
    for x in s['records']:
        j=read(x['job']['path']);c=read(x['curves']['path']);cold=read(x['independent_cold_load']['path'])
        assert j['dataset_sha256']==sha(ROOT/'data/dataset.npz') and j['protocol_sha256']==sha(ROOT/'data/protocol.json')
        assert not c['outer_labels_used_for_selection'] and c['selected_settings']['parent_used'] is False
        assert all(z['schedule_horizon']==256 and not z['query_labels_used_for_gradient'] for z in c['selection']+c['refit'])
        assert c['selected_settings']['target_specific_internal_selection']
        for row in c['selection']:
            if row['epoch']>0:assert all(v>0 for v in row['gradient_norm_by_group'].values())
        compact.append(dict(job_id=j['job_id'],target_epochs=x['target_epochs'],cold_load=cold,
            bounded_local_delta_only=read(x['result']['path'])['score_delta_vs_same_local_parent'],
            selection=c['selection'],refit=c['refit']))
    configs=r['proposed_configs'];assert len(configs)==2
    assert [x['config']['initialization'] for x in configs]==['neutral','dataaware']
    assert all(x['config']['max_epochs']==256 and not x['requires_warm_experts'] for x in configs)
    report=dict(time=datetime.now(timezone.utc).isoformat(),status='ROOT_READ_SOURCE_HISTORY_TESTS_AND_BOUND_WORKER_PENDING_INDEPENDENT_REVIEW',
        ready_sha256=sha(d/'READY_FOR_ROOT_REVIEW.json'),module_sha256=sha(d/r['module']),
        ready_path_bindings=checked,history_path_bindings=history_checked,smoke_path_bindings=smoke_checked,
        root_read_actual_new_and_historical_source=True,root_read_mechanism_tests=True,
        root_read_actual_worker_selection_refit_curves=True,
        tested_boundary='Two complete target-native graphs, internal target-specific checkpoints; fit-only X/Y preprocessing and initialization; original256 clock retained in refit; no parent inputs or external weights.',
        causal_motivation=r['causal_motivation'],exact_control=r['exact_control'],
        historical_coverage_scope=h['scan_definition'],historical_exact_components=h['exact_source_components'],
        bounded_evidence=compact,full_budget_benefit_unknown=True,new_candidate=False,
        not_full_DreamRSI_RRSI_or_RealMLP=True,official_scores_used=False)
    put(ROOT/'reviews/B13_DATAAWARE_ROOT_ENGINEERING_REVIEW.json',report)
    g=ROOT/'gpu_handoff';audit=read(g/'GPU_HANDOFF_AUDIT.json')
    source_checked=0
    for name,digest in audit['source_sha256'].items():assert sha(ROOT/name)==digest;source_checked+=1
    for name,digest in audit['private_input_sha256'].items():assert sha(ROOT/name)==digest
    assert len(audit['job_aggregates'])==84 and not audit['frozen_source_hash_mismatches']
    assert not any(audit['actions'].values()) and not audit['candidate']['new_validated_candidate']
    gpu=dict(time=datetime.now(timezone.utc).isoformat(),status='ROOT_REVIEWED_AGGREGATE_HANDOFF_NOT_GPU_EXECUTION',
        audit_sha256=sha(g/'GPU_HANDOFF_AUDIT.json'),markdown_sha256=sha(g/'GPU_HANDOFF.md'),
        frozen_sources_rechecked=source_checked,job_count_at_audit=84,
        interpretation='Worker elapsed includes preparation, selection, refit and save; not pure training time. Existing fit descent/internal deterioration does not establish compute as the cause. New B13 full-budget training is not part of this prior84 snapshot.',
        limitations=audit['limitations'],no_GPU_or_remote_action=True)
    put(ROOT/'reviews/GPU_HANDOFF_ROOT_REVIEW.json',gpu)
    print(json.dumps(dict(status=report['status'],ready_bindings=checked,history_bindings=history_checked,
        smoke_bindings=smoke_checked,gpu_frozen_sources=source_checked),ensure_ascii=False))

if __name__=='__main__':main()
