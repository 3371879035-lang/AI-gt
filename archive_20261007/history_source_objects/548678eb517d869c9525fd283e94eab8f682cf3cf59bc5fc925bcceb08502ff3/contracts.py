"""Small generated loss/lineage contracts; no numeric package/official IO."""
import copy,json,pathlib,sys,unittest
sys.dont_write_bytecode=True
import function_origin as s
def proof():
    fit=[0,1,2];q=[3,4]
    return dict(fit_ids=fit,query_ids=q,worker_target_ids=fit,normalizer_fit_ids=fit,fullfit_parent_fit_ids=fit,
        unique_w07_members=19,mutable_pool_members=13,pool_coefficient_mass=.42767857142857143,
        full_function_query_replay_exact=True,original_round10_preserved=True,query_truth_fields_present=False,query_labels_used=False,
        fullfit_parent_label_ancestors=fit,oof_parent_label_ancestors=fit,mutable_pool_label_ancestors=fit,calibration_label_ancestors=fit)
class Contract(unittest.TestCase):
    def test_current_fit_fullfunction_allowed_not_oof(self):
        p=s.boundary(proof());self.assertTrue(p['fit_full_parent_own_label_path']);self.assertFalse(p['fit_self_risk_is_honest_oof'])
    def test_all_ancestors_exclude_b(self):
        for field in ('fullfit_parent','oof_parent','mutable_pool','calibration'):
            p=proof();p[field+'_label_ancestors']=[0,1,3]
            with self.assertRaises(ValueError):s.boundary(p)
    def test_query_truth_physically_absent(self):
        p=proof();p['worker_target_ids']=[0,1,2,3]
        with self.assertRaises(ValueError):s.boundary(p)
    def test_not_full2754_parent(self):
        p=proof();p['fullfit_parent_fit_ids']=[0,1,2,5]
        with self.assertRaises(ValueError):s.boundary(p)
    def test_not_normalized13_subset(self):
        for key,value in (('unique_w07_members',13),('pool_coefficient_mass',1.)):
            p=proof();p[key]=value
            with self.assertRaises(ValueError):s.boundary(p)
    def test_query_replay_and_round10_required(self):
        for key in ('full_function_query_replay_exact','original_round10_preserved'):
            p=proof();p[key]=False
            with self.assertRaises(ValueError):s.boundary(p)
    def test_epoch0_query_matches_strong_parent(self):
        self.assertEqual(s.scalar_probe(128.,[10.,20.],[10.,20.],[.03125,.05267857142857143],0.,100.),128.)
    def test_origin_changes_learning_gradient_at_same_mutable_state(self):
        # A synthetic point between two positive origins: the normalized L1
        # gradients oppose each other, although both query functions start equal.
        old,new=[s.origin(arm,[2.],[8.])[0] for arm in s.ARMS]
        self.assertEqual(s.native_l1_derivative(old,5.,1.,5.),-.2)
        self.assertEqual(s.native_l1_derivative(new,5.,1.,5.),.2)
    def test_equal_origins_null_intervention(self):
        self.assertEqual(s.origin(s.ARMS[0],[6.],[6.]),s.origin(s.ARMS[1],[6.],[6.]))
    def test_unrestricted_coupling_not_coefficient_mass_scaled(self):
        self.assertEqual(s.scalar_probe(100.,[10.],[10.],[.03125],.1,100.),110.)
    def test_complete_function_role_coefficients(self):
        members=[dict(index=i,seed=i) for i in range(19)]
        for i in range(6,19):members[i]['rebuilt_job']='pool'+str(i)
        recipe=dict(members=members,roles={'base6':list(range(7)),'top16':[7,8,5,9,10,6,11,12,13,14,15,16,0,17,18,2]})
        roles=s.full_function_roles(recipe)
        self.assertEqual(len(roles['trainable_pool13']),13)
        self.assertAlmostEqual(roles['mutable_coefficient_mass'],.42767857142857143,places=15)
        self.assertAlmostEqual(roles['trainable_pool13'][0]['coefficient'],.05267857142857143,places=15)
        self.assertTrue(all(x['coefficient']==.03125 for x in roles['trainable_pool13'][1:]))
    def test_scope_no_numerical_import(self):
        self.assertFalse(any(k.split('.')[0] in ('numpy','torch','scipy') for k in sys.modules))
if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contract))
    path=pathlib.Path(__file__).resolve().parent/'CONTRACT_REPORT.json'
    path.write_text(json.dumps(dict(status='SCI_LOSS_BOUNDARY_STDLIB_PASS' if result.wasSuccessful() else 'FAILED',
        tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),official_decodes=0,new_official_fits=0,
        new_model_loads=0,new_generated_model_fits=0,scope='Synthetic scalar loss and declared lineage only; no actual learner/teacher replay'),indent=2),'utf-8')
    sys.exit(0 if result.wasSuccessful() else 1)
