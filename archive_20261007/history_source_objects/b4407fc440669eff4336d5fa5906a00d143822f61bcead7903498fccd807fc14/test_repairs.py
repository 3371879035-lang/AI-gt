"""Injected effects only. No subprocess, numerical imports, or real process reads."""
import copy, importlib.util, pathlib, unittest
from test_generated import Fixture, m
P=pathlib.Path(__file__).resolve().parent
class Repairs(unittest.TestCase):
    def test_exact_preexisting_replay(self):
        f=Fixture();c,v=f.ready();who=dict(pid=888,create_time=50.,exe=v['fit_argv'][0],cmdline=v['fit_argv']);f.live[888]=who
        c.launcher=lambda r:dict(identity=who,intent_id=r['intent_id'],nonce=r['nonce'])
        self.assertEqual(c.tick_fit(),'INDETERMINATE');self.assertEqual(f.calls,[]);self.assertTrue(f.store.snapshot()['reservations'])
    def test_preexisting_with_future_creation_still_rejected(self):
        f=Fixture();c,v=f.ready();who=dict(pid=888,create_time=200.,exe=v['fit_argv'][0],cmdline=v['fit_argv']);f.live[888]=who
        c.launcher=lambda r:dict(identity=who,intent_id=r['intent_id'],nonce=r['nonce'])
        self.assertEqual(c.tick_fit(),'INDETERMINATE')
    def test_absent_but_predates_intent(self):
        f=Fixture();c,v=f.ready()
        def launch(r):
            who=dict(pid=888,create_time=99.,exe=r['argv'][0],cmdline=r['argv']);f.live[888]=who
            return dict(identity=who,intent_id=r['intent_id'],nonce=r['nonce'])
        c.launcher=launch;self.assertEqual(c.tick_fit(),'INDETERMINATE')
    def test_nonce_intent_and_boolean_not_evidence(self):
        for mode in ('nonce','intent','boolean'):
            f=Fixture();c,v=f.ready();original=f.launch
            def launch(r):
                result=original(r)
                if mode=='nonce':result['nonce']='replayed'
                elif mode=='intent':result['intent_id']='other'
                else:result['fresh']=True
                return result
            c.launcher=launch;self.assertEqual(c.tick_fit(),'INDETERMINATE')
    def test_incomplete_inventory_blocks_before_start(self):
        f=Fixture();c,v=f.ready();c.inventory=lambda:None
        with self.assertRaises(m.Rejected):c.tick_fit()
        self.assertEqual(f.calls,[]);self.assertEqual(f.store.starts,{})
    def test_single_sample_deadline_advancing_clock(self):
        f=Fixture();c,v=f.persisted();counter=[100.]
        def clock():counter[0]+=1;return counter[0]
        c.clock=clock;c.request_cold('job_a',60)
        ticket=f.store.snapshot()['cold_queue'][0];self.assertEqual(ticket['deadline']-ticket['enqueued_at'],60.)
    def test_cold_replay_is_indeterminate_token_retained(self):
        f=Fixture();c,v=f.persisted();f.exit_fit();c.request_cold('job_a')
        argv=v['python_prefix']+['--resume-cold',v['resume_arm']];who=dict(pid=888,create_time=50.,exe=argv[0],cmdline=argv);f.live[888]=who
        c.launcher=lambda r:dict(identity=who,intent_id=r['intent_id'],nonce=r['nonce'])
        self.assertEqual(c.tick_cold(),'INDETERMINATE');self.assertTrue(f.store.snapshot()['cold_active']['uncertain'])
