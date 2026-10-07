"""Safety contracts for a shared-computer executor."""
from pathlib import Path
import hashlib,json,os,tempfile,unittest
from unittest.mock import patch
from runner import alive,identity,validate_job,actual_arm_state,ROOT
class RunnerContracts(unittest.TestCase):
    def test_exact_identity(self):
        r=identity(os.getpid());self.assertTrue(alive(r))
        self.assertFalse(alive({**r,'create_time':r['create_time']-8}))
        self.assertFalse(alive({**r,'cmdline':r['cmdline']+['foreign']}))
    def test_foreign_job_rejected(self):
        with self.assertRaises(ValueError):validate_job(dict(root=r'D:\AI+钢铁'))
    def test_source_hash_prevents_dispatch(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'snapshots') as t:
            p=Path(t);source=p/'experiment_worker.py';source.write_text('print(1)',encoding='utf-8')
            job=dict(root=str(ROOT),source_directory=str(p),source_files={'experiment_worker.py':'wrong'})
            with self.assertRaises(ValueError):validate_job(job)
    def test_path_escape_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'snapshots') as t:
            job=dict(root=str(ROOT),source_directory=t,source_files={'../../worker_template.py':'not_used'})
            with self.assertRaises(ValueError):validate_job(job)
    def test_completed_report_requires_content_bound_review(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'snapshots') as t:
            base=Path(t); folder=base/'actual'/'frozen_body'; folder.mkdir(parents=True)
            report=folder/'ACTUAL_REPORT.json'
            report.write_text(json.dumps(dict(selected_settings={},outer_scored=False)),encoding='utf-8')
            review=base/'reviews'/'D1_frozen_body_ROOT_REVIEW.json'; review.parent.mkdir()
            review.write_text(json.dumps(dict(actual_report_sha256='stale')),encoding='utf-8')
            with patch('runner.ROOT',base),patch('runner.alive',return_value=False):
                self.assertTrue(actual_arm_state(folder,None)['root_review_pending'])
                review.write_text(json.dumps(dict(actual_report_sha256=hashlib.sha256(report.read_bytes()).hexdigest())),encoding='utf-8')
                state=actual_arm_state(folder,None)
                self.assertFalse(state['root_review_pending'])
                self.assertEqual(state['completion_scope'],'internal_selection_refit_engineering_only')
                report.write_text(json.dumps(dict(selected_settings={},outer_scored=True)),encoding='utf-8')
                changed=actual_arm_state(folder,None)
                self.assertTrue(changed['root_review_pending'])
                self.assertTrue(changed['outer_labels_scored'])
    def test_missing_actual_result_is_not_a_negative_result(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'snapshots') as t:
            folder=Path(t)/'full_implicit_body';folder.mkdir()
            with patch('runner.alive',return_value=True):
                state=actual_arm_state(folder,{'pid':1})
            self.assertEqual(state['status'],'running')
            self.assertIsNone(state['selected_settings'])
            self.assertIsNone(state['outer_labels_scored'])
            self.assertFalse(state['root_review_pending'])
if __name__=='__main__':unittest.main()
