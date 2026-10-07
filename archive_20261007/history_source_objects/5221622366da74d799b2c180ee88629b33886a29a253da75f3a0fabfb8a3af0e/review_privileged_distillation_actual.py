"""Complete paired feedback from immutable internal curves; no new model fits."""
from pathlib import Path
import sys, math
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runner import read, put, sha, now
from close_open_frontiers import save
S = ROOT / 'model_dream/after_forest_cascade_feedback'
E = S / 'actual_engineering'
g = read(ROOT / 'reviews/PRIVILEGED_DISTILLATION_SOURCE_ROOT_REVIEW.json')
assert all(sha(S / n) == h for n, h in g['source_files'].items())
C = read(E / 'COMPACT.json')
assert C['status'] == 'ENGINEERING_COMPLETE' and not C['pending'] and not C['outer_scored']
arms = {}
all_curves = {}
fits = stages = epochs = 0
for arm, v in C['results'].items():
    s = v['summary']; P = E / 'PRIVATE' / arm
    assert v['exit_code'] == 0 and s['selected_epoch'] == 0
    assert all(s[k] for k in ('same_cold_exact','fresh_cold_exact','learned_same_fresh_exact','exact_parent_epoch0','iron_unchanged'))
    assert not s['outer_labels_decoded'] and not s['outer_scored'] and s['minimum_available_gib'] >= 5
    assert all(sha(P / n) == h for n, h in read(P / 'MANIFEST.json').items())
    q = read(P / 'CURVES.json'); r = read(P / 'REPORT.json'); d = r['selection_diagnostics']
    assert len(q['selection']) == 81 and len(q['refit']) == 1
    assert [z['epoch'] for z in q['selection']] == list(range(81))
    assert min(z['selection_time_mae_min'] for z in q['selection']) == s['parent_inner_mae_min']
    assert all(z['selection_time_mae_min'] > s['parent_inner_mae_min'] for z in q['selection'][1:])
    assert d['teacher_Time_targets_crossfit'] and d['student_inputs_raw_X_only']
    assert not d['worker_query_labels_in_teacher'] and not d['parent_Time_in_training_features']
    assert all(t['Time_label_overlap'] == 0 for t in d['teacher_fold_trace'])
    assert d['teacher_native_fits'] == 3 and d['student_native_fits'] == 1
    assert r['learned_student_input_width'] == r['learned_raw_prep_width'] == 24
    assert r['refit_diagnostics']['teacher_native_fits'] == r['refit_diagnostics']['student_native_fits'] == 0
    for z in q['selection'][1:]:
        assert math.isclose(z['mixed_empirical_L1_min'], .5*(z['fit_time_mae_min']+z['soft_time_mae_min']), rel_tol=1e-12)
    all_curves[arm] = q['selection']
    fits += s['total_native_fits']; stages += s['total_boost_stages']; epochs += s['total_actual_epochs']
    arms[arm] = dict(selected_epoch=0, parent_inner_min=s['parent_inner_mae_min'],
        best_learned_inner_min=min(z['selection_time_mae_min'] for z in q['selection'][1:]),
        first_fit_min=q['selection'][1]['fit_time_mae_min'], last_fit_min=q['selection'][-1]['fit_time_mae_min'],
        first_mixed_L1_min=q['selection'][1]['mixed_empirical_L1_min'], last_mixed_L1_min=q['selection'][-1]['mixed_empirical_L1_min'],
        crossfit_teacher_Time_MAE_min=d['teacher_soft_MAE_min'],
        learned_full80_same_fresh_exact=True, selected_parent_refit_same_fresh_exact=True,
        minimum_available_gib=s['minimum_available_gib'], seconds=s['seconds'],
        curves_sha256=sha(P / 'CURVES.json'), report_sha256=sha(P / 'REPORT.json'), manifest_sha256=sha(P / 'MANIFEST.json'))
wins = sum(b['selection_time_mae_min'] < a['selection_time_mae_min'] for a,b in zip(all_curves['zero_privilege'][1:], all_curves['observed_iron'][1:]))
assert wins == 0 and fits == 8 and stages == 640 and epochs == 160
result = save('PRIVILEGED_DISTILLATION_ROOT_ENGINEERING_RESULT_REVIEW.json',
    'MODEL_PRIVILEGED_DISTILLATION_INTERNAL_PAIR', 'MODEL_DREAM_PRIVILEGED_CROSSFIT_TIME_DISTILLATION', arms,
    'Observed fit-Iron changes crossfit soft targets and slightly reduces teacher held-Time MAE9.68935→9.65832min. Student mixed L1 and actual inner error decline through all80stages, but observedIron is worse than zeroPrivilege at every matched learned prefix (80/80). Best learned inner10.90477 versus10.83889min, both weak compared with4.98994min matched W07; both select0. Privilege therefore has no observed transfer benefit in this fixed recipe. Weak cold teacher/student approximation and hard/soft L1 target mismatch remain plausible; neither is isolated as unique cause. Continued downward learning curves do not certify convergence or refute all distillation. No epoch0 refit teacher/student fit was made; the full80-stage learned selection student was independently cold-loaded, so selected parent persistence is not being mistaken for learner persistence. Stop this fixed pilot and return complete causal feedback to the proposal model; no parameter rescue, no outer score, no candidate.',
    dict(source_sha256=sha(S / 'main.py'), helper_sha256=sha(E / 'run.py'), compact_sha256=sha(E / 'COMPACT.json'), source_gate_sha256=sha(ROOT / 'reviews/PRIVILEGED_DISTILLATION_SOURCE_ROOT_REVIEW.json')),
    actual_worker_fits=4, actual_native_fits=fits, actual_boost_stages=stages, actual_student_stages=epochs,
    treatment_wins_at_equal_student_prefix=wins, matched_learned_prefixes=80,
    teacher_soft_target_change_not_sufficient_for_student_gain=True,
    own_refit_selected_zero_skipped_native_training=True, fixed_recipe_stopped=True,
    full_author_reproduction=False)
print(result)
