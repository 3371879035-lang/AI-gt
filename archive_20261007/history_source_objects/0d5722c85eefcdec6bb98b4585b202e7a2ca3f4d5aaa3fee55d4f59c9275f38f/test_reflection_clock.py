import importlib.util
from datetime import datetime, timezone, timedelta
from unittest import TestCase, main
from unittest.mock import patch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
s=importlib.util.spec_from_file_location('reflection_clock_under_test',ROOT/'reflection_clock.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

class ReflectionTriggerContracts(TestCase):
    def current(self): return datetime(2026,10,4,1,0,tzinfo=timezone.utc)
    def old(self,minutes):
        return {'last_complete_utc':(self.current()-timedelta(minutes=minutes)).isoformat(),
                'consumed_results':{'report.json':'old'},'active_reflection':None}
    def decision(self,state,files):
        with patch.object(m,'state',return_value=state),patch.object(m,'result_files',return_value=files):
            return m.due(self.current())
    def test_no_result_before_90_minutes_not_due(self):
        self.assertFalse(self.decision(self.old(89),{'report.json':'old'})['due'])
    def test_exactly_90_minutes_due_even_without_results(self):
        self.assertTrue(self.decision(self.old(90),{'report.json':'old'})['due'])
    def test_new_result_triggers_immediately(self):
        d=self.decision(self.old(1),{'report.json':'new'})
        self.assertTrue(d['due']);self.assertEqual(d['new_results'],{'report.json':'new'})
    def test_running_reflection_not_duplicated(self):
        s=self.old(100);s['active_reflection']={'agent':'live'}
        self.assertEqual(self.decision(s,{'report.json':'new'})['status'],'ALREADY_ACTIVE_DO_NOT_DUPLICATE')
    def test_changed_report_identity_is_new_evidence(self):
        d=self.decision(self.old(1),{'report.json':'new','other.json':'other'})
        self.assertEqual(len(d['new_results']),2)
    def test_outside_root_completion_rejected(self):
        with self.assertRaises(ValueError): m.owned('../../outside.json')
    def test_completed_scorer_signal_is_a_new_result_after_persisted_was_consumed(self):
        prior=self.old(1)
        prior['consumed_results']={'model_dream/graph/PERSISTED.json':'persisted'}
        files={'model_dream/graph/PERSISTED.json':'persisted',
               'model_dream/graph/RESULT_SIGNAL.json':'scorer'}
        decision=self.decision(prior,files)
        self.assertTrue(decision['due'])
        self.assertEqual(list(decision['new_results']),['model_dream/graph/RESULT_SIGNAL.json'])

if __name__=='__main__': main()
