import importlib.util
from pathlib import Path
import numpy as np
from scipy.optimize import check_grad

s=importlib.util.spec_from_file_location('smooth',Path(__file__).resolve().parents[1]/'neural.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def data():
    rng=np.random.default_rng(31);x=rng.normal(size=(110,10));x[:,8]=np.arange(110)%2
    y=np.c_[np.full(110,400.),120+2*x[:,0]+3*x[:,5]*x[:,6]+rng.normal(size=110)]
    return x,y

def test_objective_gradient_and_convexity():
    rng=np.random.default_rng(92);A=rng.normal(size=(40,9));P=rng.normal(size=(7,9));t=rng.normal(size=40)
    a,b=rng.normal(size=(2,9))
    for loss in ('squared','smooth_absolute'):
        p=m.validate_recipe(dict(loss=loss))
        fun=lambda v:m.objective(v,A,t,P,.002,p)[0]
        jac=lambda v:m.objective(v,A,t,P,.002,p)[1]
        assert check_grad(fun,jac,a)<1e-5
        assert fun((a+b)/2)<=(fun(a)+fun(b))/2+1e-12

def test_train_only_basis_and_tensor_dimensions():
    x,y=data();p=m.validate_recipe(dict(representation='tensor'));b=m.Basis(p).fit(x[:90])
    before=m.digest(b.transform(x[:90]),b.penalty)
    z=x[90:].copy();z[:,0]+=100;b.transform(z)
    assert before==m.digest(b.transform(x[:90]),b.penalty)
    assert b.dimensions[-3:]==[25,25,25]
    assert b.penalty.shape[1]==b.transform(x).shape[1]

def test_tensor_distinguishes_equal_product():
    x,y=data();b=m.Basis(m.validate_recipe(dict(representation='tensor'))).fit(x)
    z=np.tile(b.center,(2,1));z[:,8]=0
    i,j=5,6
    z[0,i]+=b.scale[i]*.2;z[0,j]+=b.scale[j]*.8
    z[1,i]+=b.scale[i]*.4;z[1,j]+=b.scale[j]*.4
    k=sum(b.dimensions[:10]);v=b.raw(z)[:,k:k+25]
    assert not np.allclose(v[0],v[1])

def test_eval_perturbation_never_changes_fit_or_selection():
    x,y=data();p=dict(alphas=[.001,.01],maxiter=4000)
    a,ma=m.fit_predict(p,x[:90],y[:90],x[90:],feature_names=m.FEATURES)
    changed=x[90:].copy();changed[:,0]+=.3
    b,mb=m.fit_predict(p,x[:90],y[:90],changed,feature_names=m.FEATURES)
    assert ma['fitted_state_sha256']==mb['fitted_state_sha256']
    assert ma['selected_alpha']==mb['selected_alpha']
    assert ma['inner_path']==mb['inner_path']
    assert not set(ma['inner_train_indices'])&set(ma['inner_stop_indices'])
    np.testing.assert_array_equal(ma['train_predictions'],mb['train_predictions'])
    assert not np.array_equal(a,b)

def test_absolute_smooth_approximation_bound():
    p=m.validate_recipe({});e=np.array([-100.,-.01,0.,.04,99.])
    rho=np.sqrt(e**2+p['epsilon']**2)-p['epsilon']
    assert np.all(np.abs(rho-np.abs(e))<=p['epsilon']+1e-12)

def test_weighted_gradient_and_positive_training_only_weights():
    rng=np.random.default_rng(15);A=rng.normal(size=(40,9));P=rng.normal(size=(7,9));t=rng.normal(size=40)
    b=rng.normal(size=9);p=m.validate_recipe(dict(log_weighting='target'))
    p['_train_weights']=np.exp(t)/np.mean(np.exp(t))
    fun=lambda v:m.objective(v,A,t,P,.002,p)[0]
    jac=lambda v:m.objective(v,A,t,P,.002,p)[1]
    assert check_grad(fun,jac,b)<1e-5
    x,y=data();p=dict(alphas=[.001],log_weighting='target')
    _,a=m.fit_predict(p,x[:90],y[:90],x[90:],feature_names=m.FEATURES)
    z=x[90:].copy();z[:,0]+=.5
    _,b=m.fit_predict(p,x[:90],y[:90],z,feature_names=m.FEATURES)
    assert a['fitted_state_sha256']==b['fitted_state_sha256']
    assert a['inner_path']==b['inner_path']
