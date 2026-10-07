"""Local-only own-inner scoring after receipt/hash/saved-state verification.

No query truth/path enters transport, worker jobs, uploaded freeze or packets.
Architecture/dtype are read from this study's new freeze, not inherited FP64.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class LocalScalarScorer:
    simulation_only = False

    def __init__(self, freeze, freeze_sha, metric_bindings_path):
        assert sha(metric_bindings_path) == freeze['local_metric_bindings_sha256']
        self.freeze, self.freeze_sha = freeze, freeze_sha
        self.bindings = json.loads(Path(metric_bindings_path).read_text(encoding='utf-8-sig'))
        assert self.bindings['schema'] == 'local_own_inner_metric_bindings_v1'
        assert set(self.bindings) == {'schema', 'scopes'}
        assert set(self.bindings['scopes']) == {'repeat_f0_inner', 'repeat_f1_inner', 'repeat_f2_inner'}
        for scope, record in self.bindings['scopes'].items():
            assert set(record) == {'path', 'sha256'}
            p = Path(record['path']).resolve()
            assert p.is_relative_to(WORKSPACE)
            assert p.parent.name == 'metric_only' and p.name == scope + '.npz'
            assert not {'outer', 'test', '钢铁1', '钢铁2', 'dream-rsi-2'}.intersection(x.lower() for x in p.parts)
        self.truth_cache = {}

    def _truth(self, scope):
        if scope not in self.truth_cache:
            record = self.bindings['scopes'][scope]
            assert sha(record['path']) == record['sha256']
            with np.load(record['path'], allow_pickle=False) as values:
                assert {'query_ids', 'query_y'} <= set(values.files)
                ids, y = values['query_ids'].copy(), values['query_y'].astype(np.float64)
            assert y.ndim == 2 and y.shape[1] == 2 and len(ids) == len(y)
            assert np.isfinite(y).all() and (y > 0).all()
            self.truth_cache[scope] = (ids, y)
        return self.truth_cache[scope]

    def _saved_state(self, path, record, result, job):
        import torch
        module_path = HERE / 'source/packet_contract.py'
        assert sha(module_path) == self.freeze['worker_source_hashes']['source/packet_contract.py']
        spec = importlib.util.spec_from_file_location('dream_saved_state_contract', module_path)
        contract = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(contract)
        state = torch.load(path, map_location='cpu', weights_only=False)
        required = {'schema', 'method', 'seed', 'steps', 'config', 'source_hashes', 'packet_sha256',
                    'training_projection_sha256', 'initial_parameter_sha256', 'model', 'optimizer',
                    'rows_rng', 'support_rng', 'torch_cpu_rng', 'torch_cuda_rng',
                    'module_training_modes', 'trace', 'preprocessing', 'job_binding'}
        assert set(state) == required and state['schema'] == 'model_dream_complete_training_v1'
        assert contract.tree_hash(state) == record['complete_state_sha256']
        assert state['steps'] == record['step'] and state['method'] == job['method'] and state['seed'] == job['seed']
        assert state['config'] == result['config'] and state['source_hashes'] == result['source_hashes']
        assert state['packet_sha256'] == result['packet_sha256']
        assert state['initial_parameter_sha256'] == result['initial_parameter_sha256']
        binding = state['job_binding']
        assert binding == {'chain': job['chain'], 'scope': job['scope'],
                           'source_freeze_sha256': self.freeze_sha,
                           'capsule_manifest_sha256': result['capsule_manifest_sha256']}
        assert state['model'] and all(torch.is_tensor(t) and torch.isfinite(t).all() for t in state['model'].values())
        assert set(state['optimizer']) == {'state', 'param_groups'}
        ages = []
        for value in state['optimizer']['state'].values():
            assert {'step', 'exp_avg', 'exp_avg_sq'} <= set(value)
            age = value['step'].item() if torch.is_tensor(value['step']) else value['step']
            assert age == record['step'], 'Saved AdamW age disagrees with real updates'
            assert torch.isfinite(value['exp_avg']).all() and torch.isfinite(value['exp_avg_sq']).all()
            ages.append(age)
        assert record['step'] == 0 or ages, 'Counterless saved optimizer is invalid execution'
        assert isinstance(state['rows_rng'], dict) and 'bit_generator' in state['rows_rng']
        assert isinstance(state['support_rng'], dict) and 'bit_generator' in state['support_rng']
        assert state['torch_cpu_rng'].dtype == torch.uint8 and state['torch_cpu_rng'].numel() > 0
        assert isinstance(state['torch_cuda_rng'], list) and state['torch_cuda_rng']
        assert all(t.dtype == torch.uint8 and t.numel() > 0 for t in state['torch_cuda_rng'])
        def inspect(value):
            if isinstance(value, dict):
                assert not {'query_y', 'query_truth', 'outer_y', 'test_y', 'original689'}.intersection(value)
                for child in value.values(): inspect(child)
            elif isinstance(value, (list, tuple)):
                for child in value: inspect(child)
        inspect(state)
        return {'step': record['step'], 'checkpoint_sha256': sha(path),
                'complete_state_sha256': record['complete_state_sha256'], 'saved_AdamW_parameter_ages_checked': len(ages),
                'saved_model_optimizer_sampler_CPU_CUDA_RNG_checked': True,
                'CPU_decode_not_retraining_or_full_decoder_reproduction': True}

    def _prediction_hash(self, array):
        import torch
        module_path = HERE / 'source/packet_contract.py'
        assert sha(module_path) == self.freeze['worker_source_hashes']['source/packet_contract.py']
        spec = importlib.util.spec_from_file_location('dream_prediction_contract', module_path)
        contract = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(contract)
        return contract.tree_hash(torch.from_numpy(np.ascontiguousarray(array)))

    def validate_anchor(self, binding, chain, scope):
        assert set(binding) == {'schema', 'path', 'prediction_sha256', 'prediction_array_sha256',
                                'query_ids_sha256', 'chain', 'scope', 'source_freeze_sha256',
                                'source_result_sha256', 'checkpoint_sha256'}
        assert binding['schema'] == 'model_dream_verified_step0_anchor_v1'
        assert binding['chain'] == chain and binding['scope'] == scope
        assert binding['source_freeze_sha256'] == self.freeze_sha
        path = Path(binding['path']).resolve()
        assert path.is_relative_to(HERE) and path.suffix == '.npz'
        assert sha(path) == binding['prediction_sha256'], 'Initial prediction bytes changed'
        with np.load(path, allow_pickle=False) as values:
            assert set(values.files) == {'query_ids', 'prediction'}
            ids, raw = values['query_ids'].copy(), values['prediction'].copy()
        assert raw.ndim == 2 and raw.shape[1] == 2 and len(ids) == len(raw) > 1
        assert len(set(ids.tolist())) == len(ids) and np.isfinite(raw).all() and (raw > 0).all()
        assert self._prediction_hash(raw) == binding['prediction_array_sha256']
        ids_sha = hashlib.sha256(json.dumps(ids.tolist(), ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()
        assert ids_sha == binding['query_ids_sha256']
        return ids, raw.astype(np.float64)

    def score(self, result_path, job, artifact_dir, start, controller_elapsed, transport, anchor_binding):
        result_path, artifact_dir = Path(result_path), Path(artifact_dir)
        result = json.loads(result_path.read_text(encoding='utf-8-sig'))
        assert result['schema'] == 'model_dream_worker_result_v1' and result['status'] == 'complete'
        assert result['chain'] == job['chain'] and result['scope'] == job['scope']
        assert result['method'] == job['method'] and result['seed'] == job['seed']
        assert result['source_freeze_sha256'] == self.freeze_sha
        assert result['source_hashes'] == self.freeze['worker_source_hashes']
        assert result['initial_steps'] == start and result['completed_steps'] == job['target_steps']
        updates = result['completed_steps'] - start
        assert result['segment_updates'] == result['AdamW_steps_this_process'] == result['backward_calls_this_process'] == updates
        assert result.get('query_truth_physically_absent') is True and result.get('query_metrics_computed') is False
        capsule = self.freeze['capsules'][job['scope']]
        assert result['packet_sha256'] == capsule['packet_sha256']
        assert result['capsule_manifest_sha256'] == capsule['manifest_sha256']
        expected = [s for s in self.freeze['protocol']['checkpoint_steps'] if start < s <= job['target_steps'] or (start == 0 and s == 0)]
        assert [r['step'] for r in result['checkpoint_records']] == expected
        validated, audits = [], []
        for record in result['checkpoint_records']:
            decoder = transport.audit_saved(job['_controller_source_result_path'], sha(result_path),
                                            {k: v for k, v in job.items() if not k.startswith('_controller_')}, record, artifact_dir)
            checkpoint = transport.fetch(record['checkpoint'], artifact_dir / ('step' + str(record['step']).zfill(5) + '.pt'), record['checkpoint_sha256'])
            prediction = transport.fetch(record['prediction'], artifact_dir / ('prediction' + str(record['step']).zfill(5) + '.npz'), record['prediction_sha256'])
            fit = transport.fetch(record['FIT_evaluation'], artifact_dir / ('FIT_EVAL' + str(record['step']).zfill(5) + '.json'), record['FIT_evaluation_sha256'])
            audits.append(self._saved_state(checkpoint, record, result, job) | {'fresh_decoder_audit': decoder})
            with np.load(prediction, allow_pickle=False) as values:
                assert set(values.files) == {'query_ids', 'prediction'}
                query_ids = values['query_ids'].copy()
                raw_prediction = values['prediction'].copy()
            assert raw_prediction.ndim == 2 and raw_prediction.shape[1] == 2 and len(query_ids) == len(raw_prediction)
            assert len(set(query_ids.tolist())) == len(query_ids) and len(query_ids) > 0
            assert np.isfinite(raw_prediction).all() and (raw_prediction > 0).all()
            assert self._prediction_hash(raw_prediction) == record['prediction_array_sha256']
            fit_data = json.loads(fit.read_text(encoding='utf-8-sig'))
            assert fit_data['schema'] == 'model_dream_FIT_diagnostic_v1'
            assert fit_data['FIT_training_diagnostic_not_independent_validation'] is True
            assert fit_data['query_truth_accessed'] is False
            fit_wmape = np.asarray(fit_data['FIT_wmape_by_target'])
            assert fit_wmape.shape == (2,) and np.isfinite(fit_wmape).all() and (fit_wmape >= 0).all()
            assert np.isfinite(fit_data['FIT_local_score'])
            validated.append((record, query_ids, raw_prediction.astype(np.float64), prediction, fit_data))
            if record['step'] == 0:
                assert anchor_binding is None
                anchor_binding = {'schema': 'model_dream_verified_step0_anchor_v1', 'path': str(prediction),
                    'prediction_sha256': record['prediction_sha256'],
                    'prediction_array_sha256': record['prediction_array_sha256'],
                    'query_ids_sha256': hashlib.sha256(json.dumps(query_ids.tolist(), ensure_ascii=False,
                        allow_nan=False).encode('utf-8')).hexdigest(),
                    'chain': job['chain'], 'scope': job['scope'], 'source_freeze_sha256': self.freeze_sha,
                    'source_result_sha256': sha(result_path), 'checkpoint_sha256': record['checkpoint_sha256']}
        assert anchor_binding is not None
        anchor_ids, anchor = self.validate_anchor(anchor_binding, job['chain'], job['scope'])
        assert all(np.array_equal(qids, anchor_ids) and p.shape == anchor.shape for _, qids, p, _, _ in validated)
        # Truth is touched ONLY after every checkpoint's decoder/bytes/state/
        # prediction schema/array identity and FIT diagnostic passed the gate.
        ids, y = self._truth(job['scope'])
        points = []
        for record, query_ids, p, prediction, fit_data in validated:
            assert np.array_equal(query_ids, ids) and p.shape == y.shape
            assert np.array_equal(anchor_ids, ids) and anchor.shape == y.shape
            wmape = np.abs(y - p).sum(0) / np.abs(y).sum(0)
            gain = 50 * (np.abs(y - anchor) - np.abs(y - p)) / np.abs(y).sum(0) * len(y)
            paired_se = float(gain.sum(1).std(ddof=1) / np.sqrt(len(y)))
            fit_score = float(fit_data['FIT_local_score'])
            points.append({'step': record['step'], 'score': float(100 - 50 * wmape.sum()),
                'paired_se': paired_se, 'FIT_local_score': fit_score,
                'checkpoint_reference': record['checkpoint'], 'checkpoint_sha256': record['checkpoint_sha256'],
                'segment_terminal': record['step'] == job['target_steps']})
        audit = {'schema': 'local_saved_state_data_hash_audit_v1', 'passed': True,
                 'worker_result_sha256': sha(result_path), 'source_freeze_sha256': self.freeze_sha,
                 'checkpoints': audits, 'official_verified_own_inner_only': True,
                 'query_labels_or_path_sent_to_transport': False, 'independent_training_noise_calibrated': False}
        audit_path = artifact_dir / 'LOCAL_SAVED_STATE_DATA_AUDIT.json'
        with audit_path.open('x', encoding='utf-8') as file: json.dump(audit, file, ensure_ascii=False, indent=2)
        aggregate = {'schema': 'local_own_inner_feedback_receipt_v1', 'source_freeze_sha256': self.freeze_sha,
            'execution_valid': True, 'own_inner_only': True, 'chain': job['chain'], 'scope': job['scope'],
            'points': points, 'completed_updates': job['target_steps'], 'elapsed_seconds': result['elapsed_seconds'],
            'controller_elapsed_seconds': max(controller_elapsed, result['elapsed_seconds']),
            'worker_receipt_sha256': sha(result_path), 'aggregate_generator_sha256': sha(__file__)}
        return {'aggregate': aggregate, 'anchor_binding': anchor_binding, 'result': result,
                'saved_state_audit_path': str(audit_path), 'saved_state_audit_sha256': sha(audit_path)}
