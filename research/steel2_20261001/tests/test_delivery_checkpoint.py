import unittest
from datetime import datetime,timezone
from runner import deadline_requires_stop

class DeliveryCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.settings={'stop_at':'2026-10-01T22:00:00+08:00','finish_active_after_checkpoint':True}
        self.after=datetime(2026,10,1,14,10,tzinfo=timezone.utc)
    def test_active_frozen_training_finishes_after_checkpoint(self):
        self.assertFalse(deadline_requires_stop(self.settings,2,at=self.after))
    def test_empty_session_closes_after_checkpoint(self):
        self.assertTrue(deadline_requires_stop(self.settings,0,at=self.after))
    def test_explicit_stop_remains_effective(self):
        self.assertTrue(deadline_requires_stop(self.settings,2,manual_stop=True,at=self.after))
