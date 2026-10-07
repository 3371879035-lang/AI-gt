import pathlib,tempfile,unittest
import numpy as np
import honest_affine_forest as m
from test_conditional_laplace_boost import NAMES,fixture

def frozen(c,epochs=3):return {**m.DEFAULTS,**c,'epochs':epochs}

class HonestAffineTests(unittest.TestCase):
    def test_exact_lad_leaf_and_outlier(self):
        x=np.arange(120).reshape(-1,1)/40;y=1+2*x[:,0]
        beta,status=m.leaf_fit(x,y)
        np.testing.assert_allclose(beta,[1,2],atol=1e-8);self.assertTrue(status['success'])
        bad=y.copy();bad[-1]+=500;robust,_=m.leaf_fit(x,bad)
        np.testing.assert_allclose(robust,[1,2],atol=1e-8)
        constant,_=m.leaf_fit(x,bad,False)
        self.assertEqual(constant[0],float(np.median(bad)));self.assertEqual(constant[1],0.)

    def test_disjoint_label_mutation_keeps_actual_regions(self):
        x,y,_=fixture(400);target=y[:,1]
        a,_=m.fit_member(x,target,14,'disjoint','affine')
        self.assertEqual(np.intersect1d(a['structure_idx'],a['estimation_idx']).size,0)
        altered=target.copy();altered[a['estimation_idx']]+=np.arange(len(a['estimation_idx']))*10
        b,_=m.fit_member(x,altered,14,'disjoint','affine')
        np.testing.assert_array_equal(a['tree'].tree_.feature,b['tree'].tree_.feature)
        np.testing.assert_array_equal(a['tree'].tree_.threshold,b['tree'].tree_.threshold)
        self.assertFalse(np.array_equal(m.member_predict(a,x),m.member_predict(b,x)))

    def test_matched_region_reuse_and_constant_controls(self):
        x,y,_=fixture(400);target=y[:,1]
        a,_=m.fit_member(x,target,14,'disjoint','affine')
        b,_=m.fit_member(x,target,14,'reuse','affine')
        c,_=m.fit_member(x,target,14,'disjoint','constant')
        for bb in (b,c):np.testing.assert_array_equal(a['tree'].tree_.threshold,bb['tree'].tree_.threshold)
        self.assertTrue(np.array_equal(b['structure_idx'],b['estimation_idx']))
        self.assertFalse(np.array_equal(m.member_predict(a,x),m.member_predict(c,x)))

    def test_query_population_isolation_and_iron_reload(self):
        x,y,p=fixture(200);q=x[:9];c={};settings=frozen(c)
        a=m.fit_predict(c,x,y,p,q,p[:9],NAMES,15,selected_settings=settings)
        b=m.fit_predict(c,x,y,p,np.r_[q,np.full((1,22),99.)],np.r_[p[:9],[[600,120]]],NAMES,15,selected_settings=settings)
        self.assertEqual(a['curves'],b['curves']);np.testing.assert_array_equal(a['prediction'],b['prediction'][:9])
        np.testing.assert_array_equal(a['prediction'][:,0],p[:9,0])
        temp=pathlib.Path(__file__).parent/'.test_temp';temp.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp) as t:
            path=pathlib.Path(t)/'m.pt';a['model'].save(path)
            np.testing.assert_array_equal(m.HonestAffineModel.load(path).predict(q,p[:9]),a['prediction'])

    def test_selection_only_count_and_current_fit_refit(self):
        x,y,p=fixture(140);a=m.fit_predict({},x[:100],y[:100],p[:100],x[100:],p[100:],NAMES,11,selection_y=y[100:])
        altered=y[100:].copy();altered[:,1]+=20
        b=m.fit_predict({},x[:100],y[:100],p[:100],x[100:],p[100:],NAMES,11,selection_y=altered)
        for aa,bb in zip(a['curves'],b['curves']):
            self.assertEqual({k:v for k,v in aa.items() if k!='selection_time_mae'},
                             {k:v for k,v in bb.items() if k!='selection_time_mae'})
        self.assertEqual(a['selected_settings']['epochs'],int(np.argmin([c['selection_time_mae'] for c in a['curves']])))
        refit=m.fit_predict({},x,y,p,x[:7],p[:7],NAMES,11,selected_settings=a['selected_settings'])
        self.assertEqual(refit['model'].center,float(np.median(y[:,1])))
        for member in refit['model'].members:
            self.assertEqual(len(member['structure_idx'])+len(member['estimation_idx']),len(x))

    def test_residual_parent_contract_and_zero_tree(self):
        x,y,p=fixture(160);q=x[:9];c={'origin':'residual'}
        a=m.fit_predict(c,x,y,p,q,p[:9],NAMES,10,selected_settings=frozen(c))
        changed=p[:9].copy();changed[:,1]+=5
        np.testing.assert_allclose(a['model'].predict(q,changed)[:,1]-a['prediction'][:,1],5)
        z=m.fit_predict(c,x,y,p,q,p[:9],NAMES,10,selected_settings=frozen(c,0))
        np.testing.assert_allclose(z['prediction'][:,1]-p[:9,1],np.median(y[:,1]-p[:,1]))

    def test_invalid_protocol_and_owned_cancellation(self):
        x,y,p=fixture(160)
        with self.assertRaises(ValueError):m.fit_predict({},x,y,p,x,p,NAMES,1)
        with self.assertRaises(ValueError):m.fit_predict({},x,y,p,x,p,NAMES,1,selected_settings=frozen({'leaf':'constant'}))
        with self.assertRaises(ValueError):m.fit_predict({'max_trees':3},x,y,p,x,p,NAMES,1,selection_y=y)
        def stop():raise RuntimeError('owned cancellation')
        with self.assertRaisesRegex(RuntimeError,'owned cancellation'):
            m.fit_predict({},x,y,p,x,p,NAMES,1,selection_y=y,callback=stop)

if __name__=='__main__':unittest.main()
