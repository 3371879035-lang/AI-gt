"""Local metric-only scorer for future immutable raw-feature experiment outputs.

This file is never uploaded to the GPU worker. It does not fit or decode a model.
Usage: D:\\python\\python.exe -X utf8 -B local_score.py --complete ..\\outputs\\COMPLETE.json

COMPLETE minimum contract (paths relative to COMPLETE's directory):
  schema: "raw_model_complete_v1", status: "COMPLETED"
  freeze: {path, sha256}
  artifacts: [{path, sha256, role}, ...] OR {name: {path, sha256, role}, ...}
  saved_decoder_audit: {path, sha256}
  evaluations: [{name, step, checkpoint:{path,sha256}, fit_eval:{path,sha256},
                 query_prediction:{path,sha256}}, ...]

Every referenced file, including freeze and audit, must occur in artifacts.
At least one artifact has role "source". FREEZE.sources lists the same source
records; FREEZE.packets = {FIT:{path,sha256}, query:{path,sha256}} binds the
already prepared private raw packets. Freeze is not inferred from mtimes.

saved_decoder_audit JSON:
  pass:true, freeze_sha256:<same>, query_truth_present:false,
  rows:[{name, checkpoint_sha256, fit_eval_sha256, query_prediction_sha256,
         saved_decode_exact:true, all_state_unchanged:true}, ...]
This requires fresh saved-decoder verification before metrics, not trajectory
retraining. Tolerance-based audits need an explicit separate protocol revision.

Each prediction file is exactly {ids: list[str], pred: tensor/array[N,2]}.
FIT_EVAL uses that same format and physical units. Target order: iron,time.
Optional expected_fit_ids_sha256 / expected_query_ids_sha256 use compact UTF-8
JSON list encoding (ensure_ascii=False, separators=(',',':')).
"""
from __future__ import annotations
from pathlib import Path
import argparse
import hashlib
import json
import os

for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '2'

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)
RUNTIME = Path(__file__).resolve().parent
METHOD = RUNTIME.parent
STUDY = METHOD.parent
RESEARCH = STUDY.parent
PACKETS = {
    'FIT': (METHOD / 'private_raw_packets/FIT.pt',
            '55fab0509c3a4c274cf17e7256214d2341d976c45e72aa8cf08134f199ff98fd'),
    'query': (METHOD / 'private_raw_packets/QUERY_FEATURES.pt',
              '1354a97eed2e62f5931e6f8b92535d5500bf15a41510b8616ec0f17c161b0f33'),
}
TRUTH_FILE = RESEARCH / 'gpu_breakthrough_20261003/metric_only/repeat_f0_inner.npz'
TRUTH_SHA256 = '69a87c2f627253b8a118592d336c2cc55fdb3d8f6b0f8bfd8c07b50c6ece2410'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def ids_sha(ids):
    return hashlib.sha256(json.dumps(ids, ensure_ascii=False,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def refs(value):
    require(isinstance(value, (dict, list)), 'Artifact/source records must be list or dictionary')
    records = list(value.values()) if isinstance(value, dict) else value
    require(records and all(isinstance(x, dict) for x in records), 'Nonempty structured records')
    return records


def local_path(base, value):
    p = (base / str(value)).resolve()
    require(p.is_relative_to(METHOD.resolve()), 'New artifacts must stay inside this isolated method')
    return p


def metric(y, pred):
    require(y.shape == pred.shape and np.isfinite(y).all() and (y > 0).all(), 'Positive physical targets')
    errors = np.abs(y - pred)
    wmape = errors.sum(axis=0) / np.abs(y).sum(axis=0)
    mae = errors.mean(axis=0)
    return {'wmape_iron': float(wmape[0]), 'wmape_time': float(wmape[1]),
            'mae_iron': float(mae[0]), 'mae_time': float(mae[1]),
            'local_score': float(100. - 50. * wmape.sum())}


def difference(a, b):
    return {k: float(a[k] - b[k]) for k in a}


def gate(complete_file):
    complete_file = complete_file.resolve()
    require(complete_file.is_relative_to(METHOD.resolve()), 'Completion must belong to this method')
    base = complete_file.parent
    complete = read_json(complete_file)
    require(complete.get('schema') == 'raw_model_complete_v1', 'Declared completion schema')
    require(complete.get('status') == 'COMPLETED', 'Finite completion required')
    records = refs(complete['artifacts'])
    catalog = {}
    for item in records:
        path = local_path(base, item['path'])
        require(path.is_file(), 'Missing artifact: ' + str(path))
        require(path != complete_file, 'Completion cannot recursively hash itself')
        expected = item['sha256']
        require(isinstance(expected, str) and len(expected) == 64, 'Full SHA256 required')
        require(sha(path) == expected, 'Artifact SHA256 mismatch: ' + str(path))
        require(path not in catalog, 'Duplicate artifact path')
        catalog[path] = item

    def bound(record):
        require(isinstance(record, dict), 'Bound artifact object required')
        path = local_path(base, record['path'])
        require(path in catalog and catalog[path]['sha256'] == record['sha256'],
                'Referenced artifact absent from verified catalog: ' + str(path))
        return path

    freeze_path = bound(complete['freeze'])
    freeze_sha = sha(freeze_path)
    freeze = read_json(freeze_path)
    source_records = refs(freeze['sources'])
    sources = {bound(x) for x in source_records}
    declared_sources = {p for p, rec in catalog.items() if rec.get('role') == 'source'}
    require(sources == declared_sources and bool(sources), 'Exact frozen source set required')

    loaded = {}
    for role, (path, expected) in PACKETS.items():
        require(sha(path) == expected, 'Immutable raw packet hash mismatch: ' + role)
        binding = freeze['packets'][role]
        require(local_path(base, binding['path']) == path.resolve() and binding['sha256'] == expected,
                'Freeze must bind exact historical scope packet: ' + role)
        loaded[role] = torch.load(path, map_location='cpu', weights_only=False)
    fit = loaded['FIT']; query = loaded['query']
    require(fit['schema'] == 'raw22_FIT_v1' and query['schema'] == 'raw22_query_features_v1', 'Raw schemas')
    require(fit['scope'] == query['scope'] == 'repeat_f0_inner', 'Exact scope')
    require(set(query) == {'schema', 'scope', 'ids', 'raw22', 'category', 'feature_names'}, 'Query schema excludes targets')
    fids = fit['ids']; qids = query['ids']
    require(len(fids) == len(set(fids)) == 1468 and len(qids) == len(set(qids)) == 368,
            'Expected exact row counts and unique IDs')
    require(not set(fids) & set(qids), 'FIT and query roles disjoint')
    require(fit['target_names'] == ['tap_iron', 'tap_time_len'], 'Physical target order')
    for key, ids in [('expected_fit_ids_sha256', fids), ('expected_query_ids_sha256', qids)]:
        if key in complete:
            require(complete[key] == ids_sha(ids), 'Declared ordered ID hash mismatch: ' + key)

    audit_path = bound(complete['saved_decoder_audit'])
    audit = read_json(audit_path)
    require(audit.get('pass') is True and audit.get('freeze_sha256') == freeze_sha,
            'Passed independently saved-decoder audit of exact freeze required')
    require(audit.get('query_truth_present') is False, 'Saved decoder audit must explicitly exclude query truth')
    require(isinstance(audit.get('rows'), list), 'Audit row bindings required')
    audited = {r['name']: r for r in audit['rows']}
    require(len(audited) == len(audit['rows']), 'Unique audit names')
    evaluations = complete['evaluations']
    require(isinstance(evaluations, list) and evaluations, 'At least one completed evaluation')
    require(len({r['name'] for r in evaluations}) == len(evaluations), 'Unique evaluation names')
    require(set(audited) == {r['name'] for r in evaluations}, 'Audit must cover exactly all evaluations')
    predictions = []

    def load_prediction(path, ids):
        obj = torch.load(path, map_location='cpu', weights_only=False)
        require(isinstance(obj, dict) and set(obj) == {'ids', 'pred'}, 'Prediction schema exactly ids/pred')
        require(isinstance(obj['ids'], list) and obj['ids'] == ids, 'Prediction ordered IDs exact')
        p = obj['pred'].detach().cpu().numpy() if isinstance(obj['pred'], torch.Tensor) else np.asarray(obj['pred'])
        require(p.shape == (len(ids), 2) and np.isfinite(p).all(), 'Finite physical predictions')
        return p.astype(np.float64)

    for row in evaluations:
        require(isinstance(row['step'], int) and row['step'] >= 0, 'Actual completed nonnegative step')
        saved = audited[row['name']]
        paths = {key: bound(row[key]) for key in ('checkpoint', 'fit_eval', 'query_prediction')}
        for key in paths:
            require(saved.get(key + '_sha256') == row[key]['sha256'], 'Audit hash mismatch: ' + row['name'] + '/' + key)
        require(saved.get('saved_decode_exact') is True and saved.get('all_state_unchanged') is True,
                'Saved decode exact and no-state-mutation checks required: ' + row['name'])
        # Checkpoint byte hash is verified above; model-specific state validation belongs to the audit.
        predictions.append((row, load_prediction(paths['fit_eval'], fids),
                            load_prediction(paths['query_prediction'], qids)))

    ref_path = STUDY / 'steel2/SAME_FIT_FULL_V16_RECEIPT.json'
    ref = read_json(ref_path)
    require(ref['ordered_FIT_equal'] and ref['ordered_query_equal'] and not ref['failed'],
            'Actual full same-FIT V16 reference receipt')
    require(sha(ref['prediction']['path']) == ref['prediction']['sha256'], 'Full V16 prediction file hash')
    scope = read_json(Path(ref['checkpoint_directory']) / 'SCOPE.json')
    require(scope['fit_ids'] == fids, 'Full V16 ordered FIT exact')
    parent = pd.read_csv(ref['prediction']['path'])
    require(parent.sample_id.tolist() == qids, 'Full V16 ordered query exact')
    parent_pred = parent[['source_iron', 'source_time']].to_numpy(np.float64)
    require(parent_pred.shape == (368, 2) and np.isfinite(parent_pred).all() and (parent_pred > 0).all(),
            'Full V16 complete physical output')
    receipt = {'pass': True, 'phase': 'ALL_GATES_PASSED_BEFORE_QUERY_TRUTH_OPEN',
               'complete_file': str(complete_file), 'complete_sha256': sha(complete_file),
               'freeze_sha256': freeze_sha, 'saved_decoder_audit_sha256': sha(audit_path),
               'artifact_count': len(catalog), 'evaluation_count': len(predictions),
               'all_sources_artifacts_checkpoint_prediction_hashes_verified': True,
               'saved_decoder_exact_and_state_unchanged_audit_required': True,
               'full_V16_same_ordered_FIT_query': True,
               'fullV16_receipt_sha256': sha(ref_path),
               'fullV16_prediction_sha256': ref['prediction']['sha256'],
               'FIT_ids_sha256': ids_sha(fids), 'query_ids_sha256': ids_sha(qids),
               'local_scorer_sha256': sha(__file__),
               'claim_boundary': 'Saved-decoder verification, not full training-trajectory reconstruction.'}
    return receipt, fit, query, predictions, parent_pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--complete', required=True, type=Path)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    output = (args.out or args.complete.parent).resolve()
    require(output.is_relative_to(METHOD.resolve()), 'Scoring output stays inside isolated method')
    require(not (output / 'SCORE.json').exists(), 'Do not overwrite an existing scientific score')
    receipt, fit, query, predictions, parent_pred = gate(args.complete)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'PRE_METRIC_GATE.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    # First and only query-target open is below, strictly after all gates are saved.
    require(sha(TRUTH_FILE) == TRUTH_SHA256, 'Known local metric-only truth file hash')
    with np.load(TRUTH_FILE, allow_pickle=False) as truth:
        require(set(truth.files) == {'query_ids', 'query_y'}, 'Local metric-only schema')
        require(truth['query_ids'].tolist() == query['ids'], 'Metric ordered query IDs exact')
        y = truth['query_y'].copy().astype(np.float64)
    fy = fit['targets'].double().numpy()
    full = metric(y, parent_pred)
    rows = []
    for record, fp, qp in predictions:
        fm = metric(fy, fp); qm = metric(y, qp)
        rows.append({'name': record['name'], 'step': record['step'], 'FIT': fm, 'query': qm,
                     'nonpositive_counts': {'FIT': (fp <= 0).sum(0).tolist(), 'query': (qp <= 0).sum(0).tolist()},
                     'candidate_valid_positive': bool((fp > 0).all() and (qp > 0).all()),
                     'query_minus_FIT': difference(qm, fm),
                     'query_minus_fullV16': difference(qm, full),
                     'checkpoint_sha256': record['checkpoint']['sha256'],
                     'fit_eval_sha256': record['fit_eval']['sha256'],
                     'query_prediction_sha256': record['query_prediction']['sha256']})
    score = {'status': 'COMPLETE_FROZEN_LOCAL_METRICS', 'scope': 'repeat_f0_inner',
             'LOCAL_ONLY': True, 'development_inner_reused': True,
             'query_truth_kept_local': True, 'rows': rows, 'fullV16': full,
             'FIT_rows': len(fit['ids']), 'query_rows': len(query['ids']),
             'gate_sha256': sha(output / 'PRE_METRIC_GATE.json'),
             'metric_truth_sha256': TRUTH_SHA256, 'scorer_sha256': sha(__file__),
             'manifest_sha256': receipt['complete_sha256'],
             'metric_signs': {'wmape_or_mae_negative_delta': 'lower error',
                              'local_score_positive_delta': 'higher local score'},
             'gap_limits': 'FIT/query means and populations differ; gap is descriptive, not a calibrated causal/noise estimate.',
             'model_selection_performed': False, 'new_training_updates': 0,
             'official_score_prediction': None, 'submission_candidate': False}
    (output / 'SCORE.json').write_text(json.dumps(score, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': score['status'], 'rows': rows, 'fullV16': full}, ensure_ascii=False))


if __name__ == '__main__':
    main()
