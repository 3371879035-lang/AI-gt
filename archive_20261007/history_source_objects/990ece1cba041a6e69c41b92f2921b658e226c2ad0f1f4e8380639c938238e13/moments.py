"""Numerical primitive only: online trajectory moments, not official FIT training."""
import numpy as np

class Moments:
    def __init__(self,dimension,maximum_rank=8):
        self.n=0;self.mean=np.zeros(dimension,dtype=np.float64)
        self.second=np.zeros(dimension,dtype=np.float64);self.deviations=[]
        self.maximum_rank=int(maximum_rank)
    def collect(self,value):
        x=np.asarray(value,dtype=np.float64)
        if x.shape!=self.mean.shape or not np.isfinite(x).all():raise ValueError('Finite fixed parameter schema')
        self.mean=(self.n*self.mean+x)/(self.n+1)
        self.second=(self.n*self.second+x*x)/(self.n+1)
        self.n+=1
        self.deviations.append(x-self.mean)
        self.deviations=self.deviations[-self.maximum_rank:]
    def variance(self):
        if not self.n:raise ValueError('No trajectory moments')
        return np.maximum(self.second-self.mean*self.mean,0.)
    def covariance(self):
        d=np.stack(self.deviations);k=len(d)
        low=d.T@d/(k-1) if k>1 else np.zeros((len(self.mean),len(self.mean)))
        return .5*(np.diag(self.variance())+low)
    def draws(self,seed=39,pairs=4):
        """Fixed antithetic quadrature from .5*(diagonal+online-deviation covariance)."""
        if not self.n:raise ValueError('No trajectory moments')
        rng=np.random.default_rng(seed);d=np.stack(self.deviations);k=len(d)
        z=rng.standard_normal((pairs,len(self.mean)))
        low=rng.standard_normal((pairs,k))@d/np.sqrt(k-1) if k>1 else np.zeros_like(z)
        offset=(z*np.sqrt(self.variance())+low)/np.sqrt(2)
        return np.concatenate([self.mean[None]+offset,self.mean[None]-offset])

def tests():
    bank=np.array([[1.,2.,-1.],[2.,1.,0.],[4.,0.,3.],[3.,4.,2.]])
    m=Moments(3,3);running=[];expected=[]
    for value in bank:
        running.append(value);expected.append(value-np.mean(running,axis=0));m.collect(value)
    np.testing.assert_allclose(m.mean,bank.mean(0),atol=1e-15,rtol=0)
    np.testing.assert_allclose(m.second,(bank*bank).mean(0),atol=1e-15,rtol=0)
    np.testing.assert_allclose(np.stack(m.deviations),np.stack(expected[-3:]),atol=1e-15,rtol=0)
    assert np.linalg.eigvalsh(m.covariance()).min()>-1e-12
    a=m.draws();np.testing.assert_allclose(a.mean(0),m.mean,atol=1e-15,rtol=0)
    np.testing.assert_array_equal(a,m.draws())
    # Zero trajectory variance remains exact; never add artificial sampling noise.
    constant=Moments(3);constant.collect(bank[0]);constant.collect(bank[0])
    np.testing.assert_array_equal(constant.draws(),np.tile(bank[0],(8,1)))
    before=m.mean.copy();beforeD=np.stack(m.deviations).copy();m.draws()
    np.testing.assert_array_equal(before,m.mean);np.testing.assert_array_equal(beforeD,np.stack(m.deviations))
    # A deterministic linear decoder averages to its output at the mean; a
    # nonlinear decoder can differ. Neither identity is a generalization result.
    np.testing.assert_allclose((a@np.array([.2,-.3,.4])).mean(),m.mean@np.array([.2,-.3,.4]),atol=1e-15)
    assert float(np.exp(a[:,0]).mean())>float(np.exp(m.mean[0]))
    return dict(passed=True,numerical_checks=8,no_official_FIT_loaded=True,
        no_model_trained=True,covariance='half population diagonal plus online-deviation low rank',
        sampling='four fixed antithetic pairs',convergence_or_true_posterior_claimed=False)

if __name__=='__main__':print(tests())
