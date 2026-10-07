"""Desktop-only metric interface; never uploaded in a training capsule.

All twelve audited terminal artifacts and all three fixed same-FIT references
are verified before calling the label provider. No query truth path appears in
any launch intent. This file does not launch training or mutate controller state.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from control_schema import (SCOPES, HEAD_KEYS, require, hash64, digest, file_sha,
                            ids_sha, validate_worker_receipt, validate_saved_audit)


def _verified_json(ref):
    require(set(ref) == {'path', 'sha256'} and hash64(ref['sha256'])
            and file_sha(ref['path']) == ref['sha256'], 'Metric metadata file identity')
    return json.loads(Path(ref['path']).read_text(encoding='utf-8-sig'))


def _prediction(ref, expected_ids_hash):
    require(file_sha(ref['path']) == ref['sha256'], 'Prediction bytes changed')
    with np.load(ref['path'], allow_pickle=False) as f:
        require(set(f.files) == {'query_ids', 'prediction'}, 'Feature-only saved prediction schema')
        ids, pred = f['query_ids'].copy(), f['prediction'].copy()
    require(ids.ndim == 1 and len(set(map(str, ids.tolist()))) == len(ids)
            and ids_sha(ids.tolist()) == expected_ids_hash, 'Ordered prediction IDs')
    require(pred.ndim == 2 and pred.shape == (len(ids), 2) and pred.dtype.kind == 'f'
            and np.isfinite(pred).all() and (pred > 0).all(), 'Two finite positive physical outputs')
    return ids, pred.astype(np.float64)


class LocalTruthProvider:
    """Only the local metric process constructs this, after explicit root scope.

    The callback is lazy; the scorer first gates every result and reference.
    Historical outer, test and original689 bindings are not admitted.
    """
    def __init__(self, binding_ref, allowed_workspace, simulation_only=False):
        self.simulation_only = bool(simulation_only)
        self.allowed_workspace = Path(allowed_workspace).resolve()
        bindings = _verified_json(binding_ref)
        require(bindings.get('schema') == 'feature_local_metric_only_bindings_v1'
                and bindings.get('simulation_only') == self.simulation_only
                and set(bindings.get('scopes', {})) == set(SCOPES), 'Only admitted own-inner metric bindings')
        self.bindings = bindings['scopes']
        self.loads = 0
        for scope, record in self.bindings.items():
            require(set(record) == {'path', 'sha256', 'ordered_query_ids_sha256'}, 'Private metric binding schema')
            p = Path(record['path']).resolve()
            require(p.is_relative_to(self.allowed_workspace) and p.parent.name == 'metric_only'
                    and p.name == scope + '.npz', 'Local metric-only path outside authorized own workspace')
            require(not {'outer', 'test', 'original689', '钢铁1', '钢铁2', 'dream-rsi-2'}.intersection(p.parts),
                    'Forbidden source is not own-inner')
            require(hash64(record['sha256']) and hash64(record['ordered_query_ids_sha256']), 'Private metric hashes')

    def load(self, scope, expected_ids_hash):
        require(scope in SCOPES, 'Unknown metric scope')
        ref = self.bindings[scope]
        require(ref['ordered_query_ids_sha256'] == expected_ids_hash
                and file_sha(ref['path']) == ref['sha256'], 'Private labels/IDs changed')
        with np.load(ref['path'], allow_pickle=False) as f:
            require(set(f.files) == {'query_ids', 'query_y'}, 'Private metric target schema')
            ids, y = f['query_ids'].copy(), f['query_y'].astype(np.float64)
        require(ids.ndim == 1 and ids_sha(ids.tolist()) == expected_ids_hash
                and len(set(map(str, ids.tolist()))) == len(ids), 'Private exact ordered query IDs')
        require(y.shape == (len(ids), 2) and np.isfinite(y).all() and (y > 0).all(), 'Physical own-inner labels')
        if not self.simulation_only:
            require(len(ids) == 368, 'Current exact own-inner scope has368rows')
        self.loads += 1
        return ids, y


def score_completed_batch(controller, reference_records, truth_provider):
    """Returns 12 candidate/3 baseline scalar receipts, no target rows.

    reference_records are local-only verified bindings to frozen actual T2
    artifacts. A pinned root reference-admission proves same-FIT recipe scope;
    merely setting a claimed score or supplying a deployment CSV is rejected.
    """
    require(truth_provider.simulation_only == controller.contract['simulation_only'], 'Metric fixture/live boundary')
    require(file_sha(__file__) == controller.contract['local_scorer_source_sha256'], 'Metric code changed after freeze')
    step = controller.state['common_head_target']
    inputs = controller.scoring_inputs(step)
    require(set(reference_records) == set(SCOPES), 'All same-FIT T2 references before truth')
    validated = []
    # Entire candidate batch gate happens before the first truth_provider.load.
    for item in inputs:
        e, intent = item['execution'], item['execution']['intent']
        result = _verified_json(dict(path=e['worker_receipt_path'], sha256=e['worker_receipt_sha256']))
        audit = _verified_json(dict(path=e['saved_audit_path'], sha256=e['saved_audit_sha256']))
        validate_worker_receipt(intent, result)
        validate_saved_audit(intent, result, e['worker_receipt_sha256'], audit)
        require(file_sha(e['terminal_checkpoint']['path']) == e['terminal_checkpoint']['sha256'], 'Saved terminal bytes changed')
        ids, p = _prediction(e['prediction'], item['scope_binding']['ordered_query_ids_sha256'])
        validated.append((item, ids, p))
    references = {}
    for scope, record in reference_records.items():
        require(set(record) == {'prediction', 'source_result', 'saved_audit', 'root_reference_admission'},
                'Exact local actual-reference artifact map')
        frozen = controller.contract['T2_reference_bindings'][scope]
        require(record['prediction']['sha256'] == frozen['prediction_sha256']
                and record['source_result']['sha256'] == frozen['source_result_sha256']
                and record['saved_audit']['sha256'] == frozen['saved_audit_sha256'], 'T2 reference changed after freeze')
        _verified_json(record['source_result'])
        _verified_json(record['saved_audit'])
        proof = _verified_json(record['root_reference_admission'])
        require(proof.get('schema') == 'feature_actual_sameFIT_T2_reference_admission_v1'
                and proof.get('simulation_only') == controller.contract['simulation_only']
                and proof.get('scope') == scope and proof.get('reference_binding') == frozen
                and proof.get('actual_same_FIT_T2') is True and proof.get('saved_source_recipe_ID_audit_passed') is True,
                'No independently admitted actual same-FIT T2 provenance')
        require(hash64(proof.get('source_recipe_version_sha256')), 'Exact same-FIT T2 recipe version')
        references[scope] = _prediction(record['prediction'], frozen['ordered_query_ids_sha256'])
    # Now, and only now, this local process is permitted to touch own-inner truth.
    truth = {s:truth_provider.load(s, controller.contract['scopes'][s]['ordered_query_ids_sha256']) for s in SCOPES}
    quality = lambda y, p: (np.abs(y-p).sum(0)/np.abs(y).sum(0)).tolist()
    baselines = {}
    for scope, (ids, p) in references.items():
        tids, y = truth[scope]
        require(np.array_equal(ids, tids) and p.shape == y.shape, 'Actual T2/metric row alignment')
        w = quality(y, p)
        baselines[scope] = dict(schema='feature_local_T2_metric_receipt_v1', simulation_only=controller.contract['simulation_only'],
            scope=scope, study_binding=controller.contract['study_binding'],
            reference_binding=controller.contract['T2_reference_bindings'][scope], actual_same_FIT_T2=True,
            own_inner_only=True, wmape_by_target=w, joint_score=100-50*sum(w),
            independent_noise_calibrated=False, local_generator_sha256=file_sha(__file__))
    feedbacks = []
    for item, ids, p in validated:
        tids, y = truth[item['scope']]
        require(np.array_equal(ids, tids) and p.shape == y.shape, 'Candidate/metric row alignment')
        e, w = item['execution'], quality(y, p)
        feedbacks.append(dict(schema='feature_local_score_receipt_v1', simulation_only=controller.contract['simulation_only'],
            chain_id=item['chain_id'], scope=item['scope'], arm=item['arm'], head_step=step,
            study_binding=controller.contract['study_binding'], worker_receipt_sha256=e['worker_receipt_sha256'],
            saved_audit_sha256=e['saved_audit_sha256'], prediction_sha256=e['prediction']['sha256'],
            ordered_query_ids_sha256=item['scope_binding']['ordered_query_ids_sha256'],
            own_inner_only=True, all12_artifacts_audited_before_truth=True, unknown_branches_scored=False,
            wmape_by_target=w, joint_score=100-50*sum(w), local_generator_sha256=file_sha(__file__),
            independent_noise_calibrated=False, audited_available_cost_seconds=e['audited_available_cost_seconds']))
    return dict(schema='feature_completed_batch_local_scoring_v1', simulation_only=controller.contract['simulation_only'],
        head_step=step, no_labels_in_feedback=True, baselines=baselines, feedback=feedbacks)
