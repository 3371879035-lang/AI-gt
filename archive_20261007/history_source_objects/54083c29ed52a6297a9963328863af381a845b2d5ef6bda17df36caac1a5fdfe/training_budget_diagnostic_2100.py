"""Diagnose completed CPU runs; do not start training or change frozen selection."""
from datetime import datetime
from common import ROOT, read, write, sha

phase = ROOT/'column_origin_v32'
rows = []
for path in sorted((phase/'results').glob('inner_C_direct*/RESULT.json')):
    result = read(path)
    curves = read(path.parent/'CURVES.json')
    before, after = curves[-2:]
    rows.append(dict(job=result['id'], elapsed_seconds=result['elapsed_seconds'],
        selected_steps=result['steps'], completed_steps=after['step'],
        previous_steps=before['step'],
        final_FIT_score=after['training']['score'],
        final_inner_score=after['selection']['score'],
        last_interval_FIT_delta=after['training']['score']-before['training']['score'],
        last_interval_inner_delta=after['selection']['score']-before['selection']['score'],
        curve_sha256=sha(path.parent/'CURVES.json')))
out = dict(checked_at=datetime.now().astimezone().isoformat(),
    source='completed actual V32 direct curves; no new training', rows=rows,
    both_still_rising=sum(x['last_interval_FIT_delta']>0 and x['last_interval_inner_delta']>0 for x in rows),
    total=len(rows),
    conclusion='Large positive final FIT and inner intervals are evidence that the fixed 320-update budget did not establish a plateau. They support an undertraining hypothesis, not proof that further training will beat T2 or C063.',
    classification_correction='The existing negative metrics remain valid for the completed recipe and budget. Rejecting the whole representation family from those metrics is not justified by a demonstrated training plateau.',
    GPU_cause_not_measured=True,
    no_CPU_GPU_benchmark=True,
    source_config_selection_rewards_unchanged=True,
    no_new_training_started=True,
    followup='A future authorized study should predeclare a larger maximum budget with training/own-inner plateau criteria and matched controls. Do not use outer or official score to extend epochs or select checkpoints.')
write(ROOT/'TRAINING_BUDGET_DIAGNOSTIC_2100.json', out)
print(dict(total=out['total'], both_still_rising=out['both_still_rising'],
    elapsed_range_seconds=[min(x['elapsed_seconds'] for x in rows),max(x['elapsed_seconds'] for x in rows)],
    last_interval_inner_delta_range=[min(x['last_interval_inner_delta'] for x in rows),max(x['last_interval_inner_delta'] for x in rows)]))
