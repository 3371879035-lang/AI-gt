import copy
import hashlib
import json
from pathlib import Path
import shutil
import unittest
import adapter_v2 as adapter

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.root = HERE / 'test_fixture'
        self.root.mkdir(exist_ok=True)
        (self.root / 'model_dream').mkdir(exist_ok=True)
        shutil.copyfile(ROOT / 'model_dream/replay.py', self.root / 'model_dream/replay.py')
        (self.root / 'model_dream/policy_v1.py').write_text("def decide(o):\n    return {'select': [e['id'] for e in o['eligible']][:o['remaining_attempts']], 'stop': False}\n", 'utf-8')
        self.ledger = []
        self.write('REVIEW_LEDGER.json', self.ledger)
        self.state = 'test_fixture/state.json'
        (HERE / self.state).unlink(missing_ok=True)
    def tearDown(self):
        # Deliberately keep fixtures and trace available to root review.
        pass
    def write(self, name, value):
        path = self.root / name
        adapter.save(path, value)
        return path
    def proposal(self, label, family, depth, parent='root'):
        source = self.root / 'snapshots' / label
        source.mkdir(parents=True, exist_ok=True)
        worker = source / 'worker.py'
        worker.write_text('# source-bound fixture ' + label, 'utf-8')
        files = {'worker.py': adapter.sha(worker)}
        source_hash = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        gate = self.write('reviews/' + label + '.json', {'status': 'ROOT_SOURCE_TESTS_REAL_SMOKE_APPROVED', 'causal_change': 'structural ' + label, 'source_files': files})
        candidates = [{'experiment_id': label + '_' + arm, 'family': family, 'module': 'worker.py',
                       'config': {'arm': arm}, 'exact_control': label + '_control'} for arm in ('control', 'child')]
        proposal = self.write('proposals/' + label + '.json', {'status': 'ROOT_APPROVED_FROZEN_BATCH',
            'source_files': files, 'source_hash': source_hash, 'root_review_path': str(gate), 'root_review_sha256': adapter.sha(gate),
            'candidates': candidates, 'expected_folds': ['dev0', 'dev1'], 'dream_depth': depth, 'dream_parent_event': parent})
        jobs = []
        for c in candidates:
            for fold in ('dev0', 'dev1'):
                job_id = c['experiment_id'] + '_' + fold
                job = dict(c, root=str(self.root), job_id=job_id, fold=fold, source_directory=str(source),
                           source_files=files, source_hash=source_hash, proposal_path=str(proposal), proposal_sha256=adapter.sha(proposal))
                self.write('jobs/' + job_id + '.json', job)
                jobs.append(job_id)
        return jobs, worker
    def clean_queue(self):
        # Confined, explicitly resolved synthetic fixture paths only.
        for folder in ('jobs', 'proposals', 'reviews', 'snapshots'):
            path = (self.root / folder).resolve()
            assert path.is_relative_to(HERE)
            if path.exists(): shutil.rmtree(path)
    def instance(self):
        path = self.root / 'model_dream/policy_v1.py'
        return adapter.Adapter(self.root, path, adapter.sha(path), self.state)
    def test_multi_family_and_pending_independent_admission(self):
        self.clean_queue()
        a, _ = self.proposal('A', 'A', 1)
        b, _ = self.proposal('B', 'B', 1)
        instance = self.instance()
        response = instance.tick({}, 2, external_pending_families=['D1_actual'])
        self.assertEqual(set(response['job_ids']), set(a + b))
        self.assertEqual(len(response['selected']), 2)
        c, _ = self.proposal('C', 'C', 1)
        self.proposal('A_child', 'A', 2)
        states = {j: {'status': 'completed'} for j in a}
        states[b[0]] = {'status': 'running'}
        response = instance.tick(states, 1, external_pending_families=['D1_actual'])
        self.assertEqual(set(response['job_ids']), set(b[1:] + c))
        trace = adapter.read(HERE / self.state)['trace'][-1]
        self.assertEqual(trace['observation']['prefix'], [])
        self.assertEqual({e['family'] for e in trace['observation']['eligible']}, {'C'})
    def test_complete_review_feedback_and_partial_bindings_excluded(self):
        self.clean_queue()
        jobs, _ = self.proposal('A', 'A', 1)
        instance = self.instance()
        first = instance.tick({}, 1)
        bound = first['contracts'][0]['source_hashes'][0]
        row = {'event_id': 'review_A', 'family': 'A', 'evidence_valid': True,
               'mean_delta_vs_matched_parent': 2, 'decision': 'reject_recipe',
               'result_bindings': [{'job': j, 'source_hash': bound} for j in jobs[:1]]}
        self.write('REVIEW_LEDGER.json', [row])
        states = {j: {'status': 'completed'} for j in jobs}
        instance.tick(states, 1)
        self.assertEqual(adapter.read(HERE / self.state)['trace'][-1]['observation']['prefix'], [])
        row = dict(row, event_id='full', result_bindings=[{'job': j, 'source_hash': bound} for j in jobs])
        self.write('REVIEW_LEDGER.json', [adapter.read(self.root/'REVIEW_LEDGER.json')[0], row])
        instance.tick(states, 1)
        prefix = adapter.read(HERE / self.state)['trace'][-1]['observation']['prefix']
        self.assertEqual(len(prefix), 1)
        self.assertTrue(prefix[0]['feedback']['family_complete'])
    def test_source_missingfold_and_results_no_peek(self):
        self.clean_queue()
        jobs, worker = self.proposal('X', 'X', 1)
        worker.write_text('changed', 'utf-8')
        r = self.instance().tick({}, 1)
        self.assertEqual(r['job_ids'], [])
        self.assertIn('Frozen source changed', r['blocked'][0]['reason'])
        self.clean_queue()
        jobs, _ = self.proposal('Y', 'Y', 1)
        (self.root/'jobs'/(jobs[0]+'.json')).unlink()
        r = self.instance().tick({}, 1)
        self.assertIn('Missing/duplicate', r['blocked'][0]['reason'])
        self.write('results/SECRET.json', {'officialscore': 999})
        self.assertNotIn('officialscore', str(adapter.read(HERE/self.state)['trace']))
    def test_same_family_duplicate_selection_and_ancestor_block(self):
        self.clean_queue()
        self.proposal('A', 'same', 1)
        self.proposal('B', 'same', 1)
        with self.assertRaisesRegex(ValueError, 'Same-family'):
            self.instance().tick({}, 2)
        self.clean_queue()
        self.proposal('child', 'other', 2, parent='pending_parent')
        self.assertEqual(self.instance().tick({}, 2)['job_ids'], [])
    def test_restricted_policy_stop_and_paths(self):
        self.clean_queue()
        self.proposal('A', 'A', 1)
        instance = self.instance()
        instance.policy.write_text("def decide(o):\n    return {'select': [], 'stop': True}\n", 'utf-8')
        instance.policy_sha = adapter.sha(instance.policy)
        r = instance.tick({}, 1)
        self.assertEqual(r['status'], 'model_review_required')
        self.assertEqual(r['job_ids'], [])
        instance.policy.write_text("import os\ndef decide(o): return {}", 'utf-8')
        instance.policy_sha = adapter.sha(instance.policy)
        with self.assertRaisesRegex(ValueError, 'capability denied'):
            instance.tick({}, 1)
        with self.assertRaisesRegex(ValueError, 'Foreign adapter state'):
            adapter.Adapter(self.root, instance.policy, instance.policy_sha, '../escaped.json')
    def test_policy_hash_and_prefix_regression(self):
        self.clean_queue()
        instance = self.instance()
        self.write('REVIEW_LEDGER.json', [{'event_id':'empty'}])
        instance.tick({}, 0)
        with self.assertRaisesRegex(ValueError, 'prefix regressed'):
            instance.tick({}, 0, observed_ledger_count=0)
        instance.policy.write_text('changed', 'utf-8')
        with self.assertRaisesRegex(ValueError, 'Policy source changed'):
            instance.tick({}, 0)

    def test_copied_real_policy_v2_parallel_integration(self):
        self.clean_queue()
        policy = self.root/'model_dream/policy_v1.py'
        shutil.copyfile(ROOT/'model_dream/parallel_next/policy_v2.py', policy)
        a, _ = self.proposal('A', 'A', 1)
        b, _ = self.proposal('B', 'B', 1)
        self.proposal('D1', 'MODEL_DREAM_D1_EXCLUDED_BILEVEL_BODY', 1)
        instance = self.instance()
        r = instance.tick({}, 2, external_pending_families=['MODEL_DREAM_D1_EXCLUDED_BILEVEL_BODY'])
        self.assertEqual(set(r['job_ids']), set(a+b))
        self.assertEqual(len(r['action']['select']), 2)
        c, _ = self.proposal('C', 'C', 1)
        states = {j:{'status':'completed'} for j in a}
        states[b[0]] = {'status':'running'}
        r = instance.tick(states, 1, external_pending_families=['MODEL_DREAM_D1_EXCLUDED_BILEVEL_BODY'])
        self.assertEqual(set(r['job_ids']), set(b[1:]+c))
        r = instance.tick(states, 0, external_pending_families=['MODEL_DREAM_D1_EXCLUDED_BILEVEL_BODY'])
        self.assertEqual(r['status'], 'model_review_required')
        self.assertEqual(set(r['job_ids']), set(b[1:]+c))
    def test_proposal_seed_pinning_and_legacy_compatibility(self):
        self.clean_queue()
        jobs, _ = self.proposal('A', 'A', 1)
        proposal_path = self.root/'proposals/A.json'
        proposal = adapter.read(proposal_path)
        proposal['job_seed'] = 123
        self.write('proposals/A.json', proposal)
        for j in jobs:
            job = adapter.read(self.root/'jobs'/(j+'.json'))
            job.update(seed=123, proposal_sha256=adapter.sha(proposal_path))
            self.write('jobs/'+j+'.json', job)
        self.assertEqual(set(self.instance().tick({}, 1)['job_ids']), set(jobs))
        job = adapter.read(self.root/'jobs'/(jobs[0]+'.json'))
        job['seed'] = 999
        self.write('jobs/'+jobs[0]+'.json', job)
        r = self.instance().tick({}, 1)
        self.assertEqual(r['status'], 'source_or_contract_attention')
        self.assertIn('Wrong proposal job seed', r['blocked'][0]['reason'])
    def test_separate_runtime_gate_and_full_d1_review(self):
        import runtime_gate
        self.clean_queue()
        gatepath = self.root/'reviews/MODEL_PARALLEL_RUNTIME_ROOT_REVIEW.json'
        gatepath.unlink(missing_ok=True)
        with self.assertRaisesRegex(ValueError, 'source review required'):
            runtime_gate.validate(self.root)
        files = {}
        for name in runtime_gate.REQUIRED:
            path = self.root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('# synthetic gate source '+name, 'utf-8')
            files[name] = adapter.sha(path)
        self.write('reviews/MODEL_PARALLEL_RUNTIME_ROOT_REVIEW.json',
                   {'status':'ROOT_MODEL_PARALLEL_POLICY_AND_RUNTIME_APPROVED',
                    'policy_path':'model_dream/parallel_next/policy_v2.py', 'source_files':files})
        runtime_gate.validate(self.root)
        (self.root/'runner.py').write_text('changed', 'utf-8')
        with self.assertRaisesRegex(ValueError, 'source changed'):
            runtime_gate.validate(self.root)
        d1path = self.root/'reviews/MODEL_DREAM_D1_ENGINEERING_FAMILY_ROOT_REVIEW.json'
        d1path.unlink(missing_ok=True)
        self.assertEqual(runtime_gate.external_pending(self.root), [runtime_gate.D1_FAMILY])
        self.write('model_execution/ACTUAL_DISPATCH_STATE.json', {'queued':['a'], 'active':{}, 'finished':{'b':{}}})
        bindings = []
        for arm in ('a','b'):
            name = 'model_execution/actual_d1/'+arm+'/ACTUAL_REPORT.json'
            path = self.write(name, {'engineering_only':True, 'secret_partial_metric':123})
            bindings.append({'arm':arm, 'path':name, 'sha256':adapter.sha(path)})
        gate = {'status':'ROOT_D1_COMPLETE_ENGINEERING_FAMILY_REVIEWED', 'family':runtime_gate.D1_FAMILY,
                'complete_family':True, 'actual_report_bindings':bindings}
        self.write('reviews/MODEL_DREAM_D1_ENGINEERING_FAMILY_ROOT_REVIEW.json', dict(gate, actual_report_bindings=bindings[:1]))
        with self.assertRaisesRegex(ValueError, 'Incomplete D1'):
            runtime_gate.external_pending(self.root)
        self.write('reviews/MODEL_DREAM_D1_ENGINEERING_FAMILY_ROOT_REVIEW.json', gate)
        self.assertEqual(runtime_gate.external_pending(self.root), [])

    def test_actual_runner_queue_integration_without_launch(self):
        import importlib.util
        import sys
        from unittest.mock import patch
        sys.path.insert(0, str(ROOT))
        spec = importlib.util.spec_from_file_location('parallel_runner_fixture', ROOT/'runner.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        runner.ROOT = self.root
        self.clean_queue()
        shutil.copyfile(ROOT/'model_dream/parallel_next/policy_v2.py', self.root/'model_dream/policy_v1.py')
        policy = self.root/'model_dream/parallel_next/policy_v2.py'
        policy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/'model_dream/parallel_next/policy_v2.py', policy)
        a, _ = self.proposal('A', 'A', 1)
        b, _ = self.proposal('B', 'B', 1)
        self.write('SETTINGS.json', {'model_family_attempt_cap':2})
        import dream_runtime.parallel_next.runtime_gate as gate_module
        files = {}
        for name in gate_module.REQUIRED:
            path = self.root/name
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('# synthetic binding', 'utf-8')
            files[name] = adapter.sha(path)
        self.write('reviews/MODEL_PARALLEL_RUNTIME_ROOT_REVIEW.json',
            {'status':'ROOT_MODEL_PARALLEL_POLICY_AND_RUNTIME_APPROVED',
             'policy_path':'model_dream/parallel_next/policy_v2.py', 'source_files':files})
        self.write('reviews/MODEL_DREAM_D1_ENGINEERING_FAMILY_ROOT_REVIEW.json', None)
        original = adapter.Adapter
        def private_adapter(root, path, digest):
            return original(root, path, digest, self.state)
        queue = [adapter.read(self.root/'jobs'/(j+'.json')) for j in a+b]
        with patch('dream_runtime.parallel_next.adapter_v2.Adapter', private_adapter):
            selected, response = runner.model_selected_queue(queue, {})
            self.assertEqual({j['job_id'] for j in selected}, set(a+b))
            selected, response = runner.model_selected_queue(queue, {})
            self.assertEqual(response['status'], 'model_review_required')
            self.assertEqual({j['job_id'] for j in selected}, set(a+b))
        trace = adapter.read(HERE/self.state)['trace']
        self.assertEqual(trace[-1]['observation']['remaining_attempts'], 0)
        self.assertEqual(trace[-1]['observation']['active_families'], ['A','B',gate_module.D1_FAMILY])

if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RuntimeTests))
    adapter.save(HERE/'SMOKE_REPORT_V2.json', {'status':'PASS' if result.wasSuccessful() else 'FAIL', 'tests_run':result.testsRun,
        'failures':len(result.failures),'errors':len(result.errors),'scope':'Synthetic filesystem contracts only; no real training/data/results/teacher/subprocess',
        'adapter_sha256':adapter.sha(HERE/'adapter_v2.py')})
    raise SystemExit(0 if result.wasSuccessful() else 1)
