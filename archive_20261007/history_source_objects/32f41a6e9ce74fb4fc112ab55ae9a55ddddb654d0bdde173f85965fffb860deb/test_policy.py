"""Necessary finite allocation/math/provenance tests; no model optimization."""
from pathlib import Path
import copy
import hashlib
import json
import math
import unittest
import numpy as np
import policy
import history_replay


def interval(gain, band=.001):
    return dict(gain=gain, band=band, lower=gain-band, upper=gain+band)


def row(step=8192, gain=.01, best_gain=.01):
    return dict(base_job=dict(stage='inner',fold='dev0',config=dict(origin='time',risk='rnc')),
        completed_steps=step,rungs=history_replay.RUNG_GRID,seconds_per_step=.01,
        last_adjacent=interval(gain),last_vs_prior_incumbent=interval(best_gain),
        feedback=[dict(interval(gain),completed_steps=step,previous_steps=6144,
                       RESULT_sha256='a'*64,INNER_METRIC_sha256='b'*64)])


class PolicyTests(unittest.TestCase):
    def test_01_loss_direction_and_determinism(self):
        p=np.array([[.01,.02],[.02,.03],[.03,.04]])
        q=p+.001
        a=policy.paired_band(p,q)
        self.assertAlmostEqual(a['gain'],.1)
        self.assertEqual(a,policy.paired_band(p,q))
        self.assertFalse(a['independent_training_variance'])

    def test_02_parent_noise_not_plateau(self):
        p=np.array([[.001,.002],[.4,.6],[1.,2.]])
        a=policy.paired_band(p,p)
        self.assertEqual(a['gain'],0.)
        self.assertEqual(a['band'],0.)
        self.assertTrue(a['parent_error_variance_not_used'])

    def test_03_reject_wrong_shapes_nonfinite(self):
        with self.assertRaises(ValueError):policy.paired_band(np.ones(3),np.ones(3))
        with self.assertRaises(ValueError):policy.paired_band(np.ones((3,2))*np.nan,np.ones((3,2)))

    def test_04_grace_no_early_effectiveness_stop(self):
        r=row(6144,-1.,-1.)
        self.assertEqual(policy.decide(r,1e9)['action'],'continue')
        self.assertEqual(policy.decide(r,1e9)['target_steps'],8192)

    def test_05_wall_deadline_can_stop_grace(self):
        d=policy.decide(row(80),0.)
        self.assertEqual(d['action'],'stop')
        self.assertFalse(d['learned_stop'])
        self.assertTrue(d['incumbent_preserved'])

    def test_06_cap_not_learned_stop(self):
        d=policy.decide(row(32768),1e9)
        self.assertEqual(d['action'],'stop')
        self.assertFalse(d['learned_stop'])

    def test_07_checkpoint_confident_decline(self):
        self.assertEqual(policy.decide(row(8192,-.02,-.03),1e9)['action'],'stop')

    def test_08_uncertain_checkpoint_gain_continue(self):
        r=row();r['last_adjacent']=interval(-.001,.002)
        r['last_vs_prior_incumbent']=interval(-.01,.02)
        self.assertEqual(policy.decide(r,1e9)['action'],'deepen')

    def test_09_decline_but_above_prior_best_continue(self):
        self.assertEqual(policy.decide(row(8192,-.02,.03),1e9)['action'],'deepen')

    def test_10_two_declines_requires_two(self):
        r=row(8192,-.02,-.03)
        p=dict(selected_rule='conditional_two_declines')
        self.assertEqual(policy.decide(r,1e9,p)['action'],'deepen')
        r['feedback'].insert(0,interval(-.02))
        self.assertEqual(policy.decide(r,1e9,p)['action'],'stop')

    def test_11_fixed_model_boundaries(self):
        with self.assertRaises(ValueError):policy.decide(row(),1e9,dict(maximum_steps=65536))
        with self.assertRaises(ValueError):policy.decide(row(),1e9,dict(minimum_observation_steps=0))
        with self.assertRaises(ValueError):policy.decide(row(),1e9,dict(selected_rule='unknown'))

    def test_12_unknown_branch_has_only_prior(self):
        r=row(0);r['feedback']=[]
        model=policy.fit_feedback([r])
        g=next(iter(model['groups'].values()))
        self.assertEqual(g['actual_feedback_count'],0)
        self.assertEqual(g['mean'],0.)
        self.assertEqual(g['variance'],policy.PRIOR_VARIANCE)
        self.assertFalse(g['unknown_arm_score_fabricated'])

    def test_13_measured_feedback_changes_priority(self):
        high=row(gain=.02);low=row(gain=-.02)
        high['base_job']['config']['risk']='rnc'
        low['base_job']['config']['risk']='mae'
        model=policy.fit_feedback([high,low])
        self.assertGreater(policy.priority(high,model),policy.priority(low,model))
        self.assertGreater(policy.priority(row(640)),policy.priority(high,model))
        self.assertEqual(model,policy.fit_feedback([high,low],history_prior={'unknown_actual_score':999}))

    def test_14_outer_feedback_rejected(self):
        r=row();r['base_job']['stage']='outer'
        with self.assertRaises(ValueError):policy.fit_feedback([r])

    def test_15_fixed_static_ignores_decline(self):
        r=row(8192,-.02,-.03)
        self.assertEqual(policy.decide(r,1e9,dict(selected_rule='static_observed'))['action'],'deepen')

    def test_16_replay_unknown_never_fabricated(self):
        ids=np.array(['a','b'])
        p=dict(step=0,score=99.,metrics={'score':99.},loss=np.ones((2,2))*.01,
               ids=ids,elapsed_seconds=1.,result_sha256='a'*64,metric_sha256='b'*64,
               strong={'metrics':{'score':99.}})
        chains=[dict(id='c',kind='toy',fold='dev0',points=[p],observed_cap=0,
                     base_job=dict(stage='inner',fold='dev0',config=dict(origin='time',risk='toy')))]
        r=history_replay.replay(chains,'conditional_checkpoint')
        self.assertEqual(r['measured_points'],1)
        self.assertEqual(r['unknown_observations'],1)
        self.assertEqual(r['fold_incumbents'],{'dev0':99.})

    def test_17_policy_tie_explicit_no_uplift(self):
        common=dict(consumed_actual_seconds=1.,fold_incumbents={'dev0':96.,'dev1':97.,'dev2':98.})
        records=[dict(common,rule=r) for r in policy.RULES]
        s=history_replay.choose_policy(records)
        self.assertEqual(s['selected_rule'],'conditional_checkpoint')
        self.assertTrue(s['tie_used'])
        self.assertFalse(s['policy_score_improvement_claimed'])

    def test_18_policy_must_preserve_every_fold(self):
        records=[dict(rule='static_observed',consumed_actual_seconds=100.,fold_incumbents={'dev0':96.,'dev1':97.,'dev2':98.}),
                 dict(rule='conditional_checkpoint',consumed_actual_seconds=10.,fold_incumbents={'dev0':95.999,'dev1':98.,'dev2':98.}),
                 dict(rule='conditional_two_declines',consumed_actual_seconds=50.,fold_incumbents={'dev0':96.,'dev1':97.,'dev2':98.})]
        self.assertEqual(history_replay.choose_policy(records)['selected_rule'],'conditional_two_declines')

    def test_19_actual_samefold_strong_reward_updates(self):
        a=row();b=row()
        a['base_job']['config']['risk']='rnc'
        b['base_job']['config']['risk']='mae'
        for r,delta in [(a,.02),(b,-.02)]:
            r['latest_metrics']={'score':96.+delta}
            r['strongest_registered_own_inner_control']={'metrics':{'score':96.},'conditional_paired_gain':interval(delta)}
        model=policy.fit_feedback([a,b])
        self.assertGreater(policy.priority(a,model),policy.priority(b,model))
        self.assertEqual(next(iter(model['groups'].values()))['actual_strong_reward_count'],1)

    def test_20_target_roles_never_pool(self):
        a=row();b=row()
        a['base_job']['config']['label_space']='residual'
        b['base_job']['config']['label_space']='absolute'
        self.assertEqual(len(policy.fit_feedback([a,b])['groups']),2)


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(PolicyTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    base=Path(__file__).resolve().parent
    def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    receipt=dict(status='passed' if result.wasSuccessful() else 'failed',tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),model_optimizer_updates=0,
        tests_scope='Conditional CI, cold grace, cap/deadline, actual feedback Bayesian ordering, unknown-arm rejection and finite replay toy checks',
        source_hashes={name:sha(base/name) for name in ('policy.py','history_replay.py','test_policy.py')})
    (base/'POLICY_TESTS.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    if not result.wasSuccessful():raise SystemExit(1)
