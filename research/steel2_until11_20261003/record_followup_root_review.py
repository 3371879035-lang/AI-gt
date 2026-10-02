"""Root review of fit-contained signal diagnosis and teacher-world serving graph."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json

ROOT = Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text('utf-8'))
def put(p, x): Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2)+'\n', 'utf-8')
def verify_bindings(x):
    count = 0
    if isinstance(x, dict):
        if 'path' in x and 'sha256' in x:
            assert sha(x['path']) == x['sha256'], x['path']
            count += 1
        for v in x.values(): count += verify_bindings(v)
    elif isinstance(x, list):
        for v in x: count += verify_bindings(v)
    return count

def main():
    now = datetime.now(timezone.utc).isoformat()
    d = ROOT/'line_mechanism/conditional_signal'
    review = read(d/'CONDITIONAL_SIGNAL_REVIEW.json')
    assert review['status'] == 'STOP_NO_VALIDATED_NEW_STRUCTURAL_PROPOSAL'
    checked = verify_bindings(review)
    tests = read(d/'BOUNDARY_TEST_REPORT.json')
    assert tests['status']=='PASS' and tests['run']==4 and tests['failures']==0 and tests['errors']==0
    assert not review['outer_labels_fit_or_memory_or_teacher_or_selection']
    assert review['only_current_selection_fit_targets_indexed']
    assert review['new_model_source'] is None and review['next_structural_proposal'] is None
    signal = dict(time=now, decision='accept_limited_diagnostic_STOP_no_residual_candidate',
        report_sha256=sha(d/'CONDITIONAL_SIGNAL_REVIEW.json'), verified_path_bindings=checked,
        engineering_tests=tests, fold_evidence=[dict(fold=f['fold'],
            parent_MAE=f['baseline_MAE'], conditional_median_MAE=f['evaluation']['nonlinear_median']['MAE'],
            conditional_median_gain_seconds=f['evaluation']['nonlinear_median']['gain_against_zero'],
            sign_AUC=f['sign_AUC'], scale_readout=f['conditional_absolute_error']) for f in review['folds']],
        diagnosis=review['scientific_diagnosis'], limitations=review['claim_limits'],
        interpretation='The fixed low-complexity residual witness fails. This is not evidence of irreducible noise or of absence of a better independent model.',
        root_read_actual_source=True, root_read_fold_controls=True,
        official_feedback_fit=False, new_training_started=False)
    put(ROOT/'reviews/FIT_CONTAINED_SIGNAL_ROOT_REVIEW.json', signal)

    d = ROOT/'line_parent_audit/honest_information/teacher_world'
    r = read(d/'TEACHER_WORLD_ENGINEERING_REPORT.json')
    assert r['status'] == 'TEACHER_WORLD_ENGINEERING_COMPLETE_PENDING_ROOT_REVIEW_NOT_FROZEN'
    for name, h in r['source_hashes'].items(): assert sha(d/name) == h, name
    assert sha(d/'world_bindings.json') == r['world_bindings_sha256']
    assert sha(d/'worker_template.py') == sha(ROOT/'worker_template.py')
    history = verify_bindings(r['history_completed'])+verify_bindings(r['history_source_hashes'])
    assert all(x['status']=='completed' for x in r['history_completed'])
    components = read(d/'component_hashes.json')
    assert len(components)==4
    for name, h in components.items(): assert sha(d/name)==h
    assert set(r['negative_binding_tests']) == {'teacher_contains_query','duplicate_teacher_hold_coverage','source_hash','checkpoint_hash','seed','recipe'}
    assert {(s['fold'],s['arm']) for s in r['smokes']} == {(f,a) for f in ('dev0','dev1') for a in ('frozen_world','learned_world')}
    compact = []
    for s in r['smokes']:
        assert s['cold_bitwise_equal'] and not s['curves']['outer_labels_used_for_selection']
        assert s['curves']['selected_settings']['max_epochs']==2
        for stage in ('selection','refit'):
            assert s['curves'][stage][0]['epoch']==0
            for row in s['curves'][stage][1:]:
                u=row['update']; assert u['raw_fit_after']<=u['raw_fit_before']+1e-13
        compact.append({k:s[k] for k in ('fold','arm','selected_epochs','delta_vs_actual_full_W07')})
        compact[-1]['selection_curve']=s['curves']['selection']
        if s['arm']=='learned_world':
            assert s['selected_epochs']==0 and s['delta_vs_frozen_world_control']==0
    for t in r['actual_function_control_tests']:
        assert t['zero_shift_exact_actual_teacherworld_mean_max_abs']==0 and t['parent_argument_independent'] and t['arbitrary_X_changes_prediction']
        assert t['teacher_world_count']==3 and abs(t['original_coefficient_sum']-.65)<1e-12
    assert all(t['no_query_labels'] for t in r['queryX_diagnostic'])
    world = dict(time=now, status='ROOT_APPROVED_SINGLE_FIXED_BUDGET_CAUSAL_PILOT_NOT_YET_FROZEN',
        engineering_report_sha256=sha(d/'TEACHER_WORLD_ENGINEERING_REPORT.json'),
        source_sha256=sha(d/'world_decoder.py'), verified_history_bindings=history,
        actual_graph_difference=r['actual_graph_difference'], causal_scope=r['causal_scope'],
        bounded_evidence=compact, limitations=r['limitations'],
        root_read_actual_source=True, root_read_binding_fault_tests=True,
        rationale='B11 used full-current-fit serving after row-excluding supervision. This distinct complete19 per-world exp recomposition explicitly tests serving at the same teacher size, with an actual epoch0 committee control. A single predeclared20-step budget completes this graph intervention; this is not a repeat seed/penalty/step sweep.',
        negative_evidence='Both two-step learned smokes select epoch0 and provide no learned gain. The static weaker committee improves only dev1; that difference must never be called a learned improvement or a candidate.',
        exact_controls=['WORLD_I0_FrozenTeacherCommittee','WORLD_I1_SharedBranchTeacherServing'],
        matched_reference='Same fold and recipe actual full W07, plus exact weaker committee control',
        planned_jobs=4, epoch_selection='internal selection only; epoch0 eligible',
        new_candidate=False, official_score_benefit=False)
    put(ROOT/'reviews/B12_TEACHER_WORLD_ROOT_ENGINEERING_REVIEW.json', world)
    p = read(ROOT/'RESEARCH_PLAN.json')
    p['conditional_signal_feedback']=signal['interpretation']+' Honest held-out median gains are negative on both current-fit sets; no conditional scale/weight correction is licensed by this diagnostic.'
    p['latest_causal_followup']=dict(status='TEACHER_WORLD_GRAPH_ROOT_REVIEWED_PENDING_FORMAL_FREEZE',
        formal_training_started=False, next_steps=['Single fixed-budget complete19 teacher-world serving intervention',
        'Independent data-aware model exact historical coverage audit; not yet a model or queued training'])
    p['B12_boundary']=world['rationale']+' '+world['negative_evidence']
    put(ROOT/'RESEARCH_PLAN.json',p)
    print(json.dumps(dict(status='ROOT_REVIEW_PASS', signal_path_bindings=checked,
        world_history_bindings=history, bounded_selected_epochs=[s['selected_epochs'] for s in r['smokes']],
        planned_formal_jobs=4),ensure_ascii=False))

if __name__=='__main__': main()
