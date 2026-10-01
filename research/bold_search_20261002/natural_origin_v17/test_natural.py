import pickle
import unittest
import numpy as np
from natural_model import score,gradient_and_fisher,fit_backtrack,create,recommended_configs


class NaturalChecks(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(17)
        self.x=rng.normal(size=(96,24));self.x[:,22:]=rng.uniform(90,150,(96,2))
        self.y=self.x[:,22:]+rng.normal(0,4,(96,2))
        self.theta=np.array([[[.2,np.log(.7)]],[[.8,np.log(1.1)]]]);self.t=np.array([[.5],[1.9]])

    def _finite_difference(self,distribution):
        g,_=gradient_and_fisher(self.theta,self.t,distribution)
        for j in range(2):
            a=self.theta.copy();b=self.theta.copy();a[...,j]+=1e-6;b[...,j]-=1e-6
            np.testing.assert_allclose((score(a,self.t,distribution)-score(b,self.t,distribution))/2e-6,g[...,j],atol=1e-8)

    def test_gaussian_gradient(self):self._finite_difference('gaussian')
    def test_laplace_gradient(self):self._finite_difference('laplace')

    def test_gaussian_fisher_expected_score_covariance(self):
        rng=np.random.default_rng(3);y=rng.normal(.2,.7,(100000,1))
        theta=np.broadcast_to(self.theta[:1],(len(y),1,2))
        g,f=gradient_and_fisher(theta,y,'gaussian')
        np.testing.assert_allclose((g**2).mean(0),f[0],rtol=.02)

    def test_laplace_fisher_expected_score_covariance(self):
        rng=np.random.default_rng(3);y=rng.laplace(.2,.7,(100000,1))
        theta=np.broadcast_to(self.theta[:1],(len(y),1,2))
        g,f=gradient_and_fisher(theta,y,'laplace')
        np.testing.assert_allclose((g**2).mean(0),f[0],rtol=.02)

    def test_gaussian_natural_formula(self):
        g,f=gradient_and_fisher(self.theta,self.t,'gaussian')
        np.testing.assert_allclose((g/f)[...,0],self.theta[...,0]-self.t)
        np.testing.assert_allclose((g/f)[...,1],.5*(1-((self.theta[...,0]-self.t)/np.exp(self.theta[...,1]))**2))

    def test_laplace_natural_formula(self):
        g,f=gradient_and_fisher(self.theta,self.t,'laplace')
        np.testing.assert_allclose((g/f)[...,0],np.exp(self.theta[...,1])*np.sign(self.theta[...,0]-self.t))

    def test_fisher_positive(self):
        for dist in ('gaussian','laplace'):
            self.assertTrue((gradient_and_fisher(self.theta,self.t,dist)[1]>0).all())

    def test_backtrack_decreases_actual_fit(self):
        g,f=gradient_and_fisher(self.theta,self.t,'gaussian')
        theta,alpha,event=fit_backtrack(self.theta,g/f,self.t,'gaussian')
        self.assertGreater(alpha,0);self.assertLess(event['after'],event['before'])

    def test_zero_direction_rejected(self):
        theta,alpha,event=fit_backtrack(self.theta,np.zeros_like(self.theta),self.t,'gaussian')
        self.assertEqual(alpha,0);np.testing.assert_array_equal(theta,self.theta)

    def test_bad_direction_not_silently_clipped(self):
        theta,alpha,event=fit_backtrack(self.theta,np.full_like(self.theta,1e30),self.t,'gaussian')
        self.assertEqual(alpha,0);np.testing.assert_array_equal(theta,self.theta)

    def test_zero_time_parent_exact(self):
        m=create(recommended_configs()[0]);m.fit(self.x,self.y,fixed=0)
        np.testing.assert_array_equal(m.predict(self.x),self.x[:,22:])

    def test_time_Iron_exact(self):
        m=create(recommended_configs()[2]);m.fit(self.x,self.y,fixed=4)
        np.testing.assert_array_equal(m.predict(self.x)[:,0],self.x[:,22])

    def test_direct_NaN_parent_fit_inference(self):
        x=self.x.copy();x[:,22:]=np.nan
        a=create(recommended_configs()[3]);a.fit(self.x,self.y,fixed=4)
        b=create(recommended_configs()[3]);b.fit(x,self.y,fixed=4)
        np.testing.assert_array_equal(a.predict(self.x),b.predict(x))

    def test_fixed_discards_selection(self):
        class Bomb:
            def __iter__(self):raise AssertionError('Selection accessed')
        m=create(recommended_configs()[0]);m.fit(self.x,self.y,selection=Bomb(),fixed=4)

    def test_selection_does_not_change_training(self):
        cfg=dict(recommended_configs()[0],max_steps=4)
        a=create(cfg);ha=a.fit(self.x,self.y,selection=(self.x,self.y))
        b=create(cfg);hb=b.fit(self.x,self.y,selection=(self.x,self.y*1.1))
        self.assertEqual([r['training'] for r in ha['curves']],[r['training'] for r in hb['curves']])

    def test_saved_model_exact(self):
        m=create(recommended_configs()[0]);m.fit(self.x,self.y,fixed=4)
        np.testing.assert_array_equal(m.predict(self.x),pickle.loads(pickle.dumps(m)).predict(self.x))

    def test_paired_initial_density_and_median(self):
        a=create(recommended_configs()[0]);ha=a.fit(self.x,self.y,fixed=0)
        b=create(recommended_configs()[1]);hb=b.fit(self.x,self.y,fixed=0)
        np.testing.assert_array_equal(a.predict(self.x),b.predict(self.x))
        self.assertEqual(ha['curves'][0]['fit_NLL_original_unit'],hb['curves'][0]['fit_NLL_original_unit'])

    def test_natural_and_ordinary_actually_different(self):
        a=create(recommended_configs()[0]);a.fit(self.x,self.y,fixed=4)
        b=create(recommended_configs()[1]);b.fit(self.x,self.y,fixed=4)
        self.assertFalse(np.array_equal(a.predict(self.x),b.predict(self.x)))

    def test_actual_coordinate_updates(self):
        m=create(recommended_configs()[0]);h=m.fit(self.x,self.y,fixed=4)
        diag=h['curves'][-1]['diagnostics']
        self.assertGreater(diag['accepted_stage_count'],0)
        self.assertGreater(diag['latest_stage']['location_update_RMS'],0)
        self.assertGreater(diag['latest_stage']['scale_update_RMS'],0)

    def test_own_selection_completed_checkpoint(self):
        cfg=dict(recommended_configs()[0],max_steps=4)
        m=create(cfg);h=m.fit(self.x,self.y,selection=(self.x,self.y))
        self.assertEqual(h['steps'],max(h['curves'],key=lambda c:c['selection']['score'])['step'])

    def test_positive_finite_prediction(self):
        m=create(recommended_configs()[3]);m.fit(self.x,self.y,fixed=4)
        self.assertTrue(np.isfinite(m.predict(self.x)).all() and (m.predict(self.x)>0).all())

    def test_feature_fit_statistics_unchanged_by_query(self):
        m=create(recommended_configs()[0]);m.fit(self.x,self.y,fixed=4)
        before=m.feature_mean.copy();m.predict(self.x*2)
        np.testing.assert_array_equal(before,m.feature_mean)

    def test_invalid_labels(self):
        y=self.y.copy();y[0,0]=np.nan
        with self.assertRaises(ValueError):create(recommended_configs()[0]).fit(self.x,y,fixed=0)

    def test_finite_stage_ceiling(self):
        with self.assertRaises(ValueError):create(recommended_configs()[0]).fit(self.x,self.y,fixed=100)


if __name__=='__main__':unittest.main()
