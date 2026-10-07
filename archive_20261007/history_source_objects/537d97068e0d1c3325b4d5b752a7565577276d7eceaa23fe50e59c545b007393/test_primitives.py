import unittest
import numpy as np
from scipy.integrate import quad
from scipy.stats import multivariate_normal
from primitives import weighted_joint,latent_draw,scale_conditional,laplace_mixture_cdf,laplace_mixture_median

class Checks(unittest.TestCase):
    def test_weighted_joint_dense_covariance(self):
        r=np.random.default_rng(51);W=r.uniform(size=(7,3));W/=W.sum(1)[:,None];e=r.normal(size=7);v=np.exp(r.normal(size=7));tau=.03
        m,L,logm=weighted_joint(W,e,v,tau);C=np.diag(v)+tau*W@W.T
        self.assertAlmostEqual(logm,multivariate_normal.logpdf(e,mean=np.zeros(7),cov=C),places=10)
        P=np.eye(3)/tau+W.T@(W/v[:,None]);np.testing.assert_allclose(L@L.T,P,atol=1e-12)
        np.testing.assert_allclose(m,np.linalg.solve(P,W.T@(e/v)),atol=1e-12)
    def test_scalar_conjugate(self):
        m,L,_=weighted_joint(np.ones((2,1)),np.array([1.,3.]),np.array([1.,2.]),2.)
        self.assertAlmostEqual(m[0],1.25);self.assertAlmostEqual((L@L.T)[0,0],2.)
    def test_normal_exponential_integral(self):
        sigma=.7
        for e in (0.,.1,1.,4.):
            density,_=quad(lambda v:np.exp(-v/sigma-e*e/(16*sigma*v))/(sigma*np.sqrt(16*np.pi*sigma*v)),0,np.inf,epsabs=1e-10)
            self.assertAlmostEqual(density,np.exp(-abs(e)/(2*sigma))/(4*sigma),places=9)
    def test_GIG_positive_moment(self):
        sigma=.7;error=1.5;n=100000;v=latent_draw(np.full(n,error),sigma,np.random.default_rng(52))
        expected=abs(error)/4+sigma/2;variance=abs(error)*sigma/8+sigma*sigma/2
        self.assertLess(abs(v.mean()-expected),5*np.sqrt(variance/n));self.assertTrue((v>0).all())
    def test_zero_residual_gamma_exact(self):
        r1=np.random.default_rng(53);r2=np.random.default_rng(53)
        np.testing.assert_array_equal(latent_draw(np.zeros(100),.7,r1),r2.gamma(.5,.7,size=100))
    def test_sigma_conditional_logjoint_ratio(self):
        r=np.array([-.3,0.,.6]);v=np.array([.1,.8,.3]);a0=3.;b0=.4;a,b=scale_conditional(r,v,a0,b0)
        def joint(s):return -(a0+1)*np.log(s)-b0/s-1.5*len(r)*np.log(s)-np.sum(v+r*r/(16*v))/s
        def conditional(s):return -(a+1)*np.log(s)-b/s
        self.assertAlmostEqual(joint(.2)-joint(.9),conditional(.2)-conditional(.9),places=12)
    def test_true_predictive_mixture_median(self):
        f=np.array([[0.,1.],[1.,1.],[8.,1.]]);b=np.array([.2,1.,.4]);m=laplace_mixture_median(f,b)
        np.testing.assert_allclose(laplace_mixture_cdf(m,f,b),.5,atol=1e-12)
        self.assertEqual(m[1],1.);self.assertGreater(abs(m[0]-f.mean(0)[0]),1.)
    def test_invalid_variance_and_latent(self):
        with self.assertRaises(ValueError):weighted_joint(np.ones((2,1)),np.ones(2),np.array([0.,1.]),.1)
        with self.assertRaises(ValueError):latent_draw(np.ones(2),0.,np.random.default_rng(1))

if __name__=='__main__':unittest.main()
