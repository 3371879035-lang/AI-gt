import copy
import hashlib
import json
from pathlib import Path
import shutil
import unittest
import adapter

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent

class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.root = HERE / 'test_fixture'
        self.root.mkdir(exist_ok=True)
        (self.root / 'model_dream').mkdir(exist_ok=True)
        shutil.copyfile(ROOT / 'model_dream/replay.py', self.root / 'model_dream/replay.py')
        shutil.copyfile(ROOT / 'model_dream/policy_v1.py', self.root / 'model_dream/policy_v1.py')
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
    def test_policy_controls_real_dispatch_batch_and_waits(self):
        self.clean_queue()
        older, _ = self.proposal('A', 'known', 1)
        fresh, _ = self.proposal('B', 'new_structure', 3)
        self.ledger = [{'event_id': 'observed', 'family': 'known', 'evidence_valid': True, 'decision': 'reject_recipe'}]
        self.write('REVIEW_LEDGER.json', self.ledger)
        instance = self.instance()
        result = instance.tick({}, 10)
        self.assertEqual(result['job_ids'], sorted(fresh))  # v1 freshness beats shallow A
        waiting = instance.tick({}, 10)
        self.assertEqual(waiting['job_ids'], sorted(fresh))
        self.assertFalse(waiting['scientific_rejection'])
        states = {j: {'status': 'running'} for j in fresh}
        self.assertEqual(instance.tick(states, 10)['job_ids'], [])
        states[fresh[0]] = {'status': 'completed'}
        self.assertEqual(instance.tick(states, 10)['status'], 'active')
        states = {j: {'status': 'completed'} for j in fresh}
        self.assertEqual(instance.tick(states, 10)['status'], 'await_root_review')
        self.assertEqual(len(adapter.read(HERE / self.state)['trace']), 1)
        self.ledger.append({'event_id': 'review_B', 'family': 'new_structure', 'decision': 'reject_recipe',
                            'evidence_valid': True, 'result_bindings': [{'job': j, 'source_hash': result['contract']['source_hashes'][0]} for j in fresh]})
        self.write('REVIEW_LEDGER.json', self.ledger)
        self.assertEqual(instance.tick(states, 9)['job_ids'], sorted(older))
    def test_changed_source_and_incomplete_control_blocked(self):
        self.clean_queue()
        jobs, worker = self.proposal('C', 'changed', 1)
        worker.write_text('changed', 'utf-8')
        result = self.instance().tick({}, 10)
        self.assertEqual(result['job_ids'], [])
        self.assertIn('Frozen source changed', result['blocked'][0]['reason'])
        self.clean_queue()
        jobs, _ = self.proposal('D', 'incomplete', 1)
        (self.root / 'jobs' / (jobs[0] + '.json')).unlink()
        result = self.instance().tick({}, 10)
        self.assertIn('Missing/duplicate', result['blocked'][0]['reason'])
    def test_stop_requests_model_revision_and_preserves_new_structure(self):
        self.clean_queue()
        self.proposal('E', 'genuinely_new', 1)
        self.ledger = [{'event_id': 'r' + str(i), 'family': 'historical_' + str(i), 'evidence_valid': True,
                        'mean_delta_vs_matched_parent': -1, 'decision': 'reject_recipe'} for i in range(8)]
        self.write('REVIEW_LEDGER.json', self.ledger)
        result = self.instance().tick({}, 20)
        self.assertEqual(result['status'], 'model_review_required')
        self.assertIn('openly review', result['proposer_instruction'])
        self.assertEqual(len(adapter.read(HERE / self.state)['trace'][0]['observation']['eligible']), 1)
    def test_metrics_and_no_unreviewed_results_input(self):
        self.clean_queue()
        self.proposal('F', 'fresh', 1)
        self.write('results/SECRET.json', {'officialscore': 1000, 'targets': [123]})
        self.write('REVIEW_LEDGER.json', [{'event_id': 'inner', 'family': 'inner', 'evidence_valid': True,
                  'decision': 'reject_recipe', 'metric': 'inner_Time_MAE_seconds', 'inner_Time_MAE': {'own': 5}}])
        result = self.instance().tick({}, 1)
        trace = adapter.read(HERE / self.state)['trace'][0]
        self.assertIsNone(trace['observation']['prefix'][0]['feedback']['parent_delta'])
        self.assertNotIn('officialscore', json.dumps(trace['observation']))
        self.assertNotIn('inner_Time_MAE"', json.dumps(trace['observation']))
        frozen = copy.deepcopy(trace['observation'])
        self.write('results/SECRET.json', {'targets': [-999]})
        contract = adapter.load_contract(self.root)
        action = contract.invoke(contract.load_policy(self.root / 'model_dream/policy_v1.py'), frozen)
        self.assertEqual(action, result['action'])
    def test_actual_completed_four_jobs_fixture_no_rerun(self):
        ledger = adapter.read(ROOT / 'REVIEW_LEDGER.json')
        job_ids = [b['job'] for b in ledger[0]['result_bindings']]
        self.assertEqual(len(job_ids), 4)
        batches, blocked = adapter.catalog(ROOT, ledger, {j: {'status': 'completed'} for j in job_ids})
        found = [b for b in batches.values() if set(b['meta']['job_ids']) == set(job_ids)]
        self.assertEqual(len(found), 1, blocked)
        self.assertEqual(found[0]['phase'], 'reviewed')
        self.assertEqual(len(found[0]['meta']['exact_controls']), 1)
    def test_failed_family_attention_is_not_scientific_rejection(self):
        self.clean_queue()
        jobs, _ = self.proposal('H', 'failed_execution', 1)
        instance = self.instance()
        instance.tick({}, 2)
        result = instance.tick({jobs[0]: {'status': 'failed'}}, 2)
        self.assertEqual(result['status'], 'execution_attention')
        self.assertEqual(result['job_ids'], [])
        self.assertFalse(result['scientific_rejection'])

    def test_pinned_policy_and_ledger_prefix(self):
        self.clean_queue()
        self.proposal('G', 'fresh', 1)
        instance = self.instance()
        instance.tick({}, 1)
        instance.policy.write_text('def decide(o): return {}', 'utf-8')
        with self.assertRaisesRegex(ValueError, 'Policy source changed'):
            instance.tick({}, 1)

if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RuntimeTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    adapter.save(HERE / 'SMOKE_REPORT.json', {'status': 'PASS' if result.wasSuccessful() else 'FAIL',
       'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
       'scope': 'Historical completed own four-job metadata fixture and synthetic competing causal batches; no training/rerun/model API',
       'adapter_sha256': adapter.sha(HERE / 'adapter.py'), 'policy_v1_sha256': adapter.sha(ROOT / 'model_dream/policy_v1.py')})
    raise SystemExit(0 if result.wasSuccessful() else 1)
