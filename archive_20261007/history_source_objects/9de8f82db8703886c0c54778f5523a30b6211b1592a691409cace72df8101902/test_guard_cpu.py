"""CPU/stdlib engineering checks; no real admissions, FIT or CUDA execution."""
from __future__ import annotations
import ast
import json
from pathlib import Path
import tempfile
import unittest
import engineering_guard as g

class GuardTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='SYNTHETIC_GUARD_',dir=Path(__file__).resolve().parent)
        self.path=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def test_no_admission_no_torch_import(self):
        manifest=self.path/'invalid_manifest.json';root=self.path/'invalid_root.json'
        manifest.write_text('{}',encoding='utf-8');root.write_text('{}',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'Closed engineering manifest'):
            g.guard(manifest,root,g.sha(root),'main')
        import sys
        self.assertNotIn('torch',sys.modules)
    def test_guard_rejects_hash_mismatch_before_schema(self):
        manifest=self.path/'invalid_manifest.json';root=self.path/'invalid_root.json'
        manifest.write_text('{}',encoding='utf-8');root.write_text('{}',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'file hash/path'):
            g.guard(manifest,root,'0'*64,'main')
    def test_exact_aggregate_and_allocation_42(self):
        journal=g.BudgetJournal(self.path)
        for scope in g.SCOPES:
            for arm in g.ARMS:
                allocations=[('main',1),('main',2),('fresh_replay',1)]
                if arm.endswith('_plain'):allocations.append(('plain_oracle',1))
                for purpose,index in allocations:
                    token=journal.reserve(scope,arm,purpose,index)
                    for event in ('backward_started','backward_completed','optimizer_started','optimizer_completed'):
                        journal.mark(token,event)
        counts=journal.summary()
        self.assertEqual(counts['reserve'],42);self.assertEqual(counts['optimizer_completed'],42)
        self.assertEqual(counts['by_purpose'],{'main':24,'fresh_replay':12,'plain_oracle':6})
        self.assertEqual(counts['research_optimizer_updates'],0)
        with self.assertRaises(ValueError):journal.reserve(g.SCOPES[0],g.ARMS[0],'main',1)
    def test_counter_call_order_and_duplicates_fail_closed(self):
        journal=g.BudgetJournal(self.path);token=journal.reserve(g.SCOPES[0],g.ARMS[0],'main',1)
        with self.assertRaisesRegex(ValueError,'operation order'):journal.mark(token,'optimizer_started')
        journal.mark(token,'backward_started')
        with self.assertRaisesRegex(ValueError,'at most once'):journal.mark(token,'backward_started')
        self.assertEqual(journal.summary()['optimizer_started'],0)
    def test_interruption_reservation_is_never_recycled(self):
        journal=g.BudgetJournal(self.path);token=journal.reserve(g.SCOPES[0],g.ARMS[0],'main',1)
        journal.mark(token,'backward_started')
        reopened=g.BudgetJournal(self.path)
        with self.assertRaisesRegex(ValueError,'retry/reuse'):reopened.reserve(g.SCOPES[0],g.ARMS[0],'main',1)
        self.assertEqual(reopened.summary()['backward_started'],1)
        self.assertEqual(reopened.summary()['backward_completed'],0)
    def test_lock_contention_does_not_admit_extra_call(self):
        journal=g.BudgetJournal(self.path)
        with journal.locked():
            with self.assertRaises(FileExistsError):journal.reserve(g.SCOPES[0],g.ARMS[0],'main',1)
        self.assertEqual(journal.summary()['reserve'],0)
    def test_per_arm_limits_and_tether_oracle_rejected(self):
        journal=g.BudgetJournal(self.path)
        for purpose,index in (('main',3),('fresh_replay',2),('plain_oracle',1)):
            with self.assertRaises(ValueError):journal.reserve(g.SCOPES[0],'identity_tether',purpose,index)
        self.assertEqual(journal.summary()['reserve'],0)
    def test_source_syntax_and_no_core_edits(self):
        for name in g.SOURCE_FILES:ast.parse((Path(__file__).resolve().parent/name).read_text(encoding='utf-8'))
        core=Path(__file__).resolve().parent.parent/'proposed_source_v1'
        import hashlib
        items={n:g.sha(core/n) for n in ('feature_model.py','adaptation_engine.py')}
        actual=hashlib.sha256(json.dumps(items,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.assertEqual(actual,g.CORE_SHA)

if __name__=='__main__':
    runner=unittest.TextTestRunner(verbosity=2);result=runner.run(unittest.defaultTestLoader.loadTestsFromTestCase(GuardTests))
    import sys
    report={'schema':'CUDA_runner_CPU_stdlib_guard_checks_v1','passed':result.wasSuccessful(),
            'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
            'runner_source_sha256':g.bundle_sha(),'core_source_sha256':g.CORE_SHA,
            'torch_imported':'torch' in sys.modules,'CUDA_executed':False,
            'actual_FIT_optimizer_updates':0,'actual_FIT_backward_calls':0,'research_updates':0,
            'synthetic_budget_journal_event_simulation_only':True,'passing_admission_created':False}
    output=Path(sys.argv[1]) if len(sys.argv)>1 else None
    if output:g.write_new(output,report)
    sys.exit(0 if result.wasSuccessful() else 1)
