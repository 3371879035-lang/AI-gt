import unittest
from research_policy import diagnose,eligible,prefix_replay,capacity,continuation

class EvidenceContracts(unittest.TestCase):
    def event(self,**kw):
        return dict(event_id='e0',problem_id='P1',expected_folds=['dev0','dev1'],
                    completed_folds=['dev0','dev1'],evidence_valid=True,**kw)
    def test_partial_fold_cannot_reject(self):
        e=self.event(); e['completed_folds']=['dev0']
        self.assertEqual(diagnose(e),'pending')
    def test_numerical_failure_not_scientific_failure(self):
        e=self.event(); e['evidence_valid']=False
        self.assertEqual(diagnose(e),'invalid_engineering')
    def test_separates_underfit_and_overfit(self):
        self.assertEqual(diagnose(self.event(matched_fit_comparison=True,fit_to_parent_error_ratio=2,outer_to_fit_error_ratio=1.02)),
                         'representation_insufficient')
        self.assertEqual(diagnose(self.event(fit_improved=True,outer_to_fit_error_ratio=4)), 'generalization_gap')
    def test_fit_vs_parent_outer_is_not_matched_underfit_evidence(self):
        self.assertEqual(diagnose(self.event(fit_to_parent_error_ratio=2,outer_to_fit_error_ratio=1.02,
            mechanism_changed=True,mean_delta_vs_exact_control=.2,mean_delta_vs_matched_parent=-1)),
            'active_but_weak_requires_new_causal_child')
    def test_own_loss_does_not_clear_serving_gate(self):
        self.assertEqual(diagnose(self.event(training_matches_serving=False,fit_improved=True)), 'objective_mismatch')
    def test_active_weak_line_can_deepen_with_causal_change(self):
        self.assertEqual(diagnose(self.event(mechanism_changed=True,mean_delta_vs_exact_control=.3,
                                            mean_delta_vs_matched_parent=-1)), 'active_but_weak_requires_new_causal_child')
        p=dict(root_reviewed_source_tests_and_smoke=True,exact_control='ctrl',one_causal_change='joint risk',
               recipe_hash='new',repeat_seed_or_parameter_only=False)
        self.assertTrue(eligible(p,[]))
        self.assertFalse(eligible({**p,'repeat_seed_or_parameter_only':True},[]))
    def test_prefix_and_resource_isolation(self):
        e=self.event(); replay=prefix_replay([e,{**e,'event_id':'e1'}])
        self.assertEqual(replay[0]['prior_events'],[]);self.assertEqual(replay[1]['prior_events'],['e0'])
        self.assertEqual(capacity(5.8,1,22,0,.9),0)
        self.assertEqual(capacity(10,20,22,0,1),0)
        self.assertEqual(capacity(10,6,22,2,1),3)
    def test_flat_adjacent_does_not_rescue_below_best(self):
        row=dict(completed_steps=16384,last_vs_prior_incumbent=dict(upper=-.01),
                 last_adjacent=dict(lower=-.001,upper=.002))
        self.assertEqual(continuation(row,8192),'stop_below_best')
        self.assertEqual(continuation({**row,'completed_steps':0},8192),'minimum_observation')
    def test_uncertainty_has_finite_patience(self):
        self.assertEqual(continuation(dict(completed_steps=10,checks_without_new_best=2),1),'stop_stagnant')
        self.assertEqual(continuation(dict(completed_steps=10,missing_diagnostic_checks=1),1),'stop_missing_evidence')
    def test_old_negative_recipe_not_repackaged(self):
        p=dict(root_reviewed_source_tests_and_smoke=True,exact_control='c',one_causal_change='newloss',recipe_hash='old')
        self.assertFalse(eligible(p,[self.event(recipe_hash='old',decision='reject_recipe',
                fit_to_parent_error_ratio=2,outer_to_fit_error_ratio=1)]))

if __name__=='__main__': unittest.main()
