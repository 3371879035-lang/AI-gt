"""Test whether model disagreement signals real residuals on labeled development OOF.

Post-hoc diagnosis only; no hidden test truth, official scores, fitting, or CSVs.
The development groups are NOT the seven actually submitted artifacts.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / '20261002_until22'
configs = ('E235_WarmExpertSharpness', 'E217_CorrectedPooledControl',
           'E215_IndividualExpertSupervision', 'E218_RelationContextAttention',
           'E255_TargetSchemaInteractionGP', 'E319_IronOrderedTrendRMSE')
prior = json.loads((ROOT / 'LOCAL_COMPLEMENTARITY_AUDIT.json').read_text('utf-8'))
expected = {x['path']: x['sha256'] for x in prior['sources']}
protocol = json.loads((SOURCE / 'data/protocol.json').read_text('utf-8-sig'))
dataset = np.load(SOURCE / 'data/dataset.npz', allow_pickle=False)
assert hashlib.sha256((SOURCE / 'data/dataset.npz').read_bytes()).hexdigest() == prior['inputs']['dataset_sha256']
assert hashlib.sha256((SOURCE / 'data/protocol.json').read_bytes()).hexdigest() == prior['inputs']['protocol_sha256']
groups = {'warm_four': [0, 1, 2, 3], 'expanded_seven': list(range(7))}
rows = {group: [] for group in groups}
all_predictions, all_truth = [], []

def diagnostic(pred, truth, indices):
    result = {}
    for column, target in enumerate(('tap_iron', 'tap_time_len')):
        selection = pred[indices, :, column]
        width = np.ptp(selection, axis=0)
        error = np.abs(pred[0, :, column] - truth[:, column])
        covered = ((truth[:, column] >= selection.min(axis=0)) &
                   (truth[:, column] <= selection.max(axis=0)))
        constant = bool(np.ptp(width) <= 1e-12)
        association = None if constant else float(spearmanr(width, error).statistic)
        bins = []
        if not constant:
            for rank, selected in enumerate(np.array_split(np.argsort(width, kind='stable'), 5)):
                bins.append(dict(width_rank_quintile=rank + 1, n=len(selected),
                                 mean_width=float(width[selected].mean()),
                                 parent_mae=float(error[selected].mean()),
                                 raw_envelope_coverage=float(covered[selected].mean())))
        result[target] = dict(width_spearman_vs_abs_parent_residual=association,
                              width_is_constant=constant, parent_mae=float(error.mean()),
                              raw_envelope_coverage=float(covered.mean()), quintiles=bins)
    return result

for fold in ('dev0', 'dev1', 'dev2'):
    arrays = []
    for config in configs:
        path = SOURCE / f'artifacts/{config}__{fold}/predictions.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected[str(path)]
        array = np.load(path, allow_pickle=False)
        assert np.array_equal(array['valid_idx'], protocol['splits'][fold]['valid'])
        assert np.array_equal(array['truth'], dataset['y'][array['valid_idx']])
        arrays.append(array)
    for array in arrays[1:]:
        assert np.array_equal(array['parent'], arrays[0]['parent'])
        assert np.array_equal(array['truth'], arrays[0]['truth'])
    predictions = np.stack([arrays[0]['parent']] + [a['pred'] for a in arrays])
    truth = arrays[0]['truth']
    for group, indices in groups.items():
        rows[group].append(dict(fold=fold, diagnostics=diagnostic(predictions, truth, indices)))
    all_predictions.append(predictions)
    all_truth.append(truth)

pred, truth = np.concatenate(all_predictions, axis=1), np.concatenate(all_truth)
output = dict(rows=len(truth), groups={name: dict(folds=rows[name],
             pooled=diagnostic(pred, truth, indices)) for name, indices in groups.items()},
             development_only=True, posthoc=True, not_actual_seven_submitted_predictions=True,
             no_official_scores_or_hidden_test_truth_used=True,
             no_interval_fitting_or_new_model_training=True,
             source_audit_sha256=hashlib.sha256((ROOT / 'LOCAL_COMPLEMENTARITY_AUDIT.json').read_bytes()).hexdigest())
(ROOT / 'RANGE_SIGNAL_DIAGNOSTIC.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', 'utf-8')
print(json.dumps({name: data['pooled'] for name, data in output['groups'].items()}, ensure_ascii=False, indent=2))
