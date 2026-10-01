"""One-time immutable evidence import and scoped proposal creation."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parent
OLD = Path(r'D:\AI+钢铁\research\overnight_20261001')


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', 'utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


imports = []
for fold in ('dev0', 'dev1', 'dev2'):
    original = OLD / 'artifacts' / f'W07b_baseline_{fold}' / 'DONE.json'
    done = read(original)
    target = ROOT / 'artifacts' / f'W07b_baseline_{fold}'
    target.mkdir(exist_ok=True)
    for key, hash_key in (('prediction_path', 'prediction_sha256'), ('metadata_path', 'metadata_sha256')):
        old_path = Path(done[key])
        new_path = target / old_path.name
        shutil.copyfile(old_path, new_path)
        if sha(new_path) != done[hash_key]:
            raise ValueError('Imported baseline digest mismatch')
        imports.append({'original': str(old_path), 'copy': str(new_path), 'sha256': sha(new_path)})
        done[key] = str(new_path)
    done['imported_from_sha256'] = sha(original)
    done['original_record'] = str(original)
    save(target / 'DONE.json', done)

for original in (OLD / 'results').glob('*.json'):
    record = read(original)
    if record.get('experiment_id') not in ('C019_PCSharedInputReliability', 'C020_AttentionSharedInputReliability'):
        continue
    target = ROOT / 'history' / 'matched_precursors' / original.stem
    target.mkdir(parents=True, exist_ok=True)
    for key in ('curves_path', 'predictions_path'):
        old_path = Path(record[key])
        new_path = target / old_path.name
        shutil.copyfile(old_path, new_path)
        record[key] = str(new_path)
    record['original_record_sha256'] = sha(original)
    record['imported_historical_evidence_not_new_training'] = True
    save(target / 'record.json', record)

base = {'family': 'orthogonal_residual', 'parent_id': 'canonical_fixed_T2_seven_network_v1',
        'seeds': [261001], 'folds': ['dev0', 'dev1', 'dev2'], 'tags': ['orthogonal_functions', 'time_residual'],
        'hypothesis': 'Independent high capacity networks lose conditional teacher structure during physical refinement. Train LAD functions directly on fold-local OOF teacher residuals; separately test orthogonal cross-functions beyond additive spline control.',
        'observed_history_ids': ['C019_PCSharedInputReliability', 'C020_AttentionSharedInputReliability'],
        'estimated_cost_seconds': 180.,
        'claims_scope': 'LOCAL ONLY; reused historical development folds; no official-score reward; spline vs orthogonal-cross is a structural control, not independent worlds'}
experiments = []
for i, interactions in enumerate((False, True)):
    eid = 'S2_C029_SplineResidualControl' if not interactions else 'S2_C030_OrthogonalCrossResidual'
    experiments.append({**base, 'experiment_id': eid, 'mechanism_id': eid,
                        'mechanism_parent_experiment': None,
                        'config': {'family': 'orthogonal_residual', 'interactions': interactions, 'task_weights': [0, 1]},
                        'experiment_order': 28 + i, 'priority': 4 + i,
                        'component_edits': ['representation/train_orthogonal_functions', 'objective/LAD_OOF_residual'],
                        'structural_edit': 'Train-only additive spline residual control' if not interactions else 'Remove train main-effect projections from physical cross-functions before fitting residuals'})
save(ROOT / 'proposals' / 'B02_orthogonal_functions.json',
     {'batch': 'S2_B02', 'created_at': datetime.now(timezone.utc).isoformat(), 'experiments': experiments})
save(ROOT / 'history' / 'ADDITIONAL_IMPORTS.json', {'imports': imports, 'old_directories_never_modified': True})
print(json.dumps({'imported_W07b_folds': 3, 'matched_precursor_records': 6, 'new_function_configs': 2}))
