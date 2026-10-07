"""Read-only model evidence analysis; writes only aggregate diagnostics.

Never uses hidden test truth or platform receipts for any fitting or selection.
The chosen configurations are an illustrative, post-hoc historical subset.
"""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / '20261002_until22'
CONFIGS = (
    'E235_WarmExpertSharpness', 'E217_CorrectedPooledControl',
    'E215_IndividualExpertSupervision', 'E218_RelationContextAttention',
    'E255_TargetSchemaInteractionGP', 'E319_IronOrderedTrendRMSE',
)
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
protocol = json.loads((SOURCE / 'data/protocol.json').read_text('utf-8-sig'))
dataset = np.load(SOURCE / 'data/dataset.npz', allow_pickle=False)
public = [json.loads(x) for x in (SOURCE / 'PUBLIC_RESEARCH_LEDGER.jsonl')
          .read_text('utf-8-sig').splitlines() if x.strip()]
records = {x['job_id']: x for x in public}
fold_results, source_files, all_truth, all_preds, row_ids = {}, [], [], [], []

def score(y, pred):
    return float(100 - 50 * np.sum(np.abs(pred - y).sum(axis=0) / y.sum(axis=0)))

def interval(y, predictions):
    low, high = predictions.min(axis=0), predictions.max(axis=0)
    inside = (y >= low) & (y <= high)
    return dict(coverage_by_target=inside.mean(axis=0).tolist(),
                covered_rows_by_target=inside.sum(axis=0).tolist(),
                simultaneous_coverage=float(inside.all(axis=1).mean()),
                mean_width_by_target=(high - low).mean(axis=0).tolist(),
                below_lower_by_target=(y < low).mean(axis=0).tolist(),
                above_upper_by_target=(y > high).mean(axis=0).tolist())

groups = {'warm_four': [0, 1, 2, 3], 'expanded_seven': list(range(7)),
          'different_four': [0, 4, 5, 6]}
for fold in ('dev0', 'dev1', 'dev2'):
    files = [SOURCE / f'artifacts/{config}__{fold}/predictions.npz' for config in CONFIGS]
    arrays = [np.load(p, allow_pickle=False) for p in files]
    truth, parent, indices = arrays[0]['truth'], arrays[0]['parent'], arrays[0]['valid_idx']
    parent_file = SOURCE / f'data/parents_w07/{fold}/predictions.npz'
    saved_parent = np.load(parent_file, allow_pickle=False)
    assert np.array_equal(indices, protocol['splits'][fold]['valid'])
    assert np.array_equal(truth, dataset['y'][indices])
    assert np.array_equal(saved_parent['valid_idx'], indices)
    assert np.array_equal(saved_parent['valid_pred'], parent)
    assert not np.intersect1d(indices, saved_parent['train_idx']).size
    for config, path, array in zip(CONFIGS, files, arrays):
        job = records[f'{config}__{fold}']
        assert digest(path) == job['prediction_sha256']
        assert np.array_equal(array['valid_idx'], indices)
        assert np.array_equal(array['truth'], truth)
        assert np.array_equal(array['parent'], parent)
        source_files.append(dict(path=str(path), sha256=digest(path),
                                 parent_prediction_sha256=digest(parent_file)))
    predictions = np.stack([parent] + [x['pred'] for x in arrays])
    base_score = score(truth, parent)
    fold_results[fold] = {name: dict(
        mean_delta=score(truth, predictions[selection].mean(axis=0)) - base_score,
        median_delta=score(truth, np.median(predictions[selection], axis=0)) - base_score,
        **interval(truth, predictions[selection])) for name, selection in groups.items()}
    all_truth.append(truth)
    all_preds.append(predictions)
    row_ids.extend(dataset['ids'][indices].tolist())

assert len(set(row_ids)) == len(row_ids) == 2065
y = np.concatenate(all_truth)
p = np.concatenate(all_preds, axis=1)
base = score(y, p[0])
models = []
for i, config in enumerate(('W07',) + CONFIGS):
    err = p[i] - y
    corr = [float(np.corrcoef(err[:, j], (p[0] - y)[:, j])[0, 1]) for j in range(2)]
    models.append(dict(config=config, matched_parent_delta=score(y, p[i]) - base,
                       error_correlation_with_parent=corr,
                       mean_abs_prediction_disagreement_with_parent=np.abs(p[i] - p[0]).mean(axis=0).tolist()))

eligible = [x for x in public if x['status'] == 'completed' and not x['algorithm_evidence_excluded']]
seconds = np.array([x['seconds'] for x in eligible])
diagnostic = dict(rows=len(y), unique_rows=len(set(row_ids)),
    target_names=dataset['target_names'].tolist(), target_units=protocol['target_units'],
    base_score_LOCAL_ONLY=base, parent_mae=np.abs(p[0] - y).mean(axis=0).tolist(),
    models=models,
    pooled_groups={name: dict(mean_delta=score(y, p[selection].mean(axis=0)) - base,
                             median_delta=score(y, np.median(p[selection], axis=0)) - base,
                             **interval(y, p[selection])) for name, selection in groups.items()},
    fold_groups=fold_results,
    timing=dict(valid_records=len(seconds), median_model_runtime_seconds=float(np.median(seconds)),
                under_60_seconds=int(np.count_nonzero(seconds < 60)),
                under_180_seconds=int(np.count_nonzero(seconds < 180)),
                max_runtime_seconds=float(seconds.max()),
                runtime_sum_not_cpu_time=float(seconds.sum())),
    inputs=dict(dataset_sha256=digest(SOURCE / 'data/dataset.npz'),
                protocol_sha256=digest(SOURCE / 'data/protocol.json'),
                public_ledger_sha256=digest(SOURCE / 'PUBLIC_RESEARCH_LEDGER.jsonl')),
    sources=source_files, validation_is_reused_development=True,
    subset_is_posthoc_illustrative_not_new_confirmation=True,
    no_hidden_test_truth=True, no_official_score_fitting=True,
    no_candidate_or_result_csv_generated=True, no_training_started=True)
(ROOT / 'LOCAL_COMPLEMENTARITY_AUDIT.json').write_text(
    json.dumps(diagnostic, ensure_ascii=False, indent=2) + '\n', 'utf-8')
print(json.dumps({k: v for k, v in diagnostic.items() if k not in ('sources', 'fold_groups')},
                 ensure_ascii=False, indent=2))
