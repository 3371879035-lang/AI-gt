import pickle
import numpy as np,torch
from models import KernelModel,FunctionalPrior,JointKernel
from common import ROOT,write

def run():
    rng=np.random.default_rng(124);x=rng.normal(size=(40,22));y=np.exp(rng.normal(scale=.07,size=(40,2)))*[500,125];q=rng.normal(size=(8,22))
    cfg=dict(order=2,kernel='rbf',log_link=True)
    n=FunctionalPrior(x,cfg,0);z=n.standard(x);t=torch.tensor(np.log(y[:,0]/y[:,0].mean()),dtype=torch.float64);phi=n(z);noise=n.log_noise.exp()
    prior=.001*(n.log_gamma**2).mean()+.0005*(n.log_amp**2).mean();l,coef,_=n.posterior(z,t)
    cov=phi@phi.T+torch.eye(len(x),dtype=torch.float64)*noise**2
    sign,det=torch.linalg.slogdet(cov);direct=.5*(t@torch.linalg.solve(cov,t)+det)/len(x)+prior
    torch.testing.assert_close(l,direct,atol=1e-9,rtol=1e-8)
    torch.testing.assert_close(coef,phi.T@torch.linalg.solve(cov,t),atol=1e-8,rtol=1e-8)
    checks=['Woodbury posterior and determinant-lemma objective match full declared GP']
    for cfg in [dict(order=1,kernel='rbf',log_link=True),dict(order=2,kernel='imq',log_link=True),dict(order=3,kernel='rbf',log_link=False,gated=True)]:
        m=KernelModel(cfg);m.fit(x,y,fixed=2,seed=42);p=m.predict(q);assert np.array_equal(p,pickle.loads(pickle.dumps(m)).predict(q))
        np.testing.assert_allclose(p,np.concatenate([m.predict(a[None]) for a in q]),rtol=1e-8,atol=1e-8);assert np.isfinite(p).all() and (p>0).all()
    checks.extend(['FIT-only centers/scales; query batch not fitted','all declared kernels checkpoint exactly replay','fixed seed and one-row batch invariance'])
    for kind in ['fixed','learned','conditional']:
        m=JointKernel(dict(order=2,kernel='imq',log_link=True,coupling=kind));m.fit(x,y,fixed=2,seed=42);p=m.predict(q);assert np.array_equal(p,pickle.loads(pickle.dumps(m)).predict(q));assert np.isfinite(p).all() and (p>0).all()
    checks.append('joint latent mapping replays without query target or actual Time')
    from controller import choose_fold,GRAMMAR
    h=[dict(fold=f,id=f+'_'+c['id'],config=c,score_delta=float(j)-2) for f in ['dev0','dev1','dev2'] for j,c in enumerate(GRAMMAR[:3])];a=choose_fold(h,'dev0')
    for r in h:
        if r['fold']!='dev0':r['score_delta']=1e6
    assert a==choose_fold(h,'dev0');checks.append('own-fold policy insensitive to other-fold outcomes')
    write(ROOT/'TESTS.json',dict(passed=len(checks),checks=checks));print(checks)
if __name__=='__main__':run()
