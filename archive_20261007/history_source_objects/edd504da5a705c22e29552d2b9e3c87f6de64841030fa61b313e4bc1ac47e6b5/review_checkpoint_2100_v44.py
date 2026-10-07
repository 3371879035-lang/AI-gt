"""Record completed measurements without choosing new models from outer labels."""
from datetime import datetime
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
PHASE = ROOT / 'correction_risk_origin_v44'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

outer = read(PHASE / 'OUTER_REVIEW.json')
assert read(PHASE / 'PRE_METRIC_GATE.json')['passed']
rows = []
for fold in ('dev0', 'dev1', 'dev2'):
    for role, parent in [('J_affine', 'F_full_delta'), ('J_cubic', 'E_cubic'), ('J_shared', 'E_shared')]:
        result = read(PHASE / 'results' / f'inner_{role}_{fold}' / 'RESULT.json')
        curves = read(PHASE / 'results' / f'inner_{role}_{fold}' / 'CURVES.json')
        measured = next(x for x in outer['rows'] if x['fold'] == fold and x['role'] == role)
        paired = next(x for x in outer['rows'] if x['fold'] == fold and x['role'] == parent)
        rows.append(dict(
            fold=fold, mechanism=role, ordinary_parent=parent,
            frozen_steps=result['steps'], inner_delta_vs_T2=result['delta_vs_T2'],
            frozen_outer_delta_vs_actual_strong=measured['delta_vs_actual_previous_winner'],
            frozen_outer_delta_vs_ordinary=measured['metrics']['score']-paired['metrics']['score'],
            completed_curve=[dict(step=x['step'], FIT_score=x['training']['score'],
                inner_score=x['selection']['score'],
                correction_Jacobian=x.get('FIT_correction_Jacobian', {})) for x in curves]
        ))
review = dict(
    checked_at=datetime.now().astimezone().isoformat(),
    stage='completed_measurements_pending_full_independent_audit',
    completed_inner=39, completed_unique_blind=35,
    pre_metric_gate_passed=True,
    audit_complete=(PHASE/'AUDIT_COMPLETED.json').exists(),
    rows=rows,
    winner=outer['aggregates'],
    local_only=True, reused_development_folds=True,
    original_confirmation_used=False, official_score_used_for_selection=False,
    no_new_candidate=True,
    diagnosis='Inner gains did not transfer to the frozen outer measurements; all new J roles remain below actual strong parents. This does not prove an irreducible noise floor or that Transformers are useless.',
    delivery_decision='Do not alter graph, epoch or mixture using outer results. Finish the already scheduled audit; do not restart failed recipes or open exploration after 21:00.',
    baseline_gap='Known desktop C063 folder contains only its submission ZIP. Complete C063 source/recipe and matched-fold reconstruction remain unresolved; prediction CSV cannot substitute for this control.',
    user_leaderboard_context=dict(user_score=96.5134, image_leader_score=96.5361,
        gap=0.0227, image_user_rank=12, source='user supplied screenshot',
        training_reward=False)
)
(ROOT/'CHECKPOINT_2100_V44_REVIEW.json').write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(dict(rows=[{k:v for k,v in x.items() if k!='completed_curve'} for x in rows],
    audit_complete=review['audit_complete'], no_new_candidate=True), ensure_ascii=False))
