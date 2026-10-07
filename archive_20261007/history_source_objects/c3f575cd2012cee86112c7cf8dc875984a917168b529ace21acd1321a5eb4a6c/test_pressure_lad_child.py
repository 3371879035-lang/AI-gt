"""Synthetic algebra tests only: no official labels, no fit_predict call."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import numpy as np
from threadpoolctl import threadpool_limits
from pressure_lad_child import Features,PressureLADModel,DEFAULTS,objective,irls_update

ROOT=Path(__file__).resolve().parent
NAMES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate',
 'humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff',
 'total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed',
 'furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']

def run():
    rng=np.random.default_rng(39);x=rng.normal(size=(192,22));x[:,-1]=rng.integers(1,3,len(x))
    x[:,9]=rng.uniform(20,60,len(x));x[:,10]=rng.uniform(30,70,len(x));x[:,11]=x[:,9]+x[:,10]
    passed=[]
    f=Features(x,NAMES,1,'pressure_child');numeric=f.numeric(x)
    closure=numeric[:,f.fields.index('pressure_closure')]
    assert np.max(abs(closure))<1e-14
    balance=numeric[:,f.fields.index('pressure_balance')]
    assert np.all(abs(balance)<=1)
    doubled=x.copy();doubled[:,9:12]*=2
    assert np.allclose(f.numeric(doubled)[:,f.fields.index('pressure_balance')],balance)
    passed.append('pressure_total_and_dimensionless_balance_are_separate_coordinates')
    a=f.transform(x);main=a[:,1:1+f.main_width];pairs=a[:,1+f.main_width:]
    assert np.max(abs(np.c_[np.ones(len(x)),main].T@pairs/len(x)))<1e-6
    passed.append('pressure_pair_surface_empirically_orthogonal_to_fit_main_space')
    original=f.main_center.copy();f.transform(x[:8]*.9)
    assert np.array_equal(original,f.main_center)
    passed.append('query_does_not_refit_pressure_basis_projection_or_scaling')
    c=dict(DEFAULTS);truth=.5*main[:,0]-.3*main[:,5];truth[0]+=12
    beta=np.zeros(f.width)
    with threadpool_limits(limits=1):
        updated,trace=irls_update(a,truth,beta,f.penalty,.2,c)
    assert np.isfinite(updated).all() and trace['accepted'] and trace['after']<=trace['before']+1e-10
    passed.append('one_synthetic_IRLS_algebra_update_has_nonincreasing_convex_fit_objective')
    u=rng.normal(size=f.width)*.02;v=rng.normal(size=f.width)*.02
    assert objective(a,truth,(u+v)/2,f.penalty,.2,c)<=(objective(a,truth,u,f.penalty,.2,c)+objective(a,truth,v,f.penalty,.2,c))/2+1e-10
    passed.append('physical_smooth_LAD_plus_quadratic_penalty_passes_convexity_midpoint_check')
    fs=[Features(x,NAMES,t,'pressure_child') for t in range(2)]
    model=PressureLADModel(c,fs,[rng.normal(size=z.width)*.01 for z in fs],np.array([500.,120.]),np.array([45.,14.]),np.array([1.,1.]))
    p=model.predict(x[:15]);saved_beta=model.beta[1].copy();model.beta[0]+=1
    assert np.array_equal(model.predict(x[:15])[:,1],p[:,1])
    model.beta[0]-=1
    passed.append('Iron_parameter_change_does_not_change_Time_function')
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        path=Path(td)/'model.pt';model.save(path)
        assert np.array_equal(model.predict(x[:15]),PressureLADModel.load(path).predict(x[:15]))
    passed.append('prediction_bitwise_save_load')
    spec=importlib.util.spec_from_file_location('isolated_structural_model',ROOT/'pressure_lad_child.py')
    isolated=importlib.util.module_from_spec(spec);spec.loader.exec_module(isolated)
    isolated_features=[isolated.Features(x,NAMES,t,'pressure_child') for t in range(2)]
    other=isolated.PressureLADModel(c,isolated_features,[rng.normal(size=z.width)*.01 for z in isolated_features],np.array([500.,120.]),np.array([45.,14.]),np.array([1.,1.]))
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        path=Path(td)/'model.pt';other.save(path)
        assert np.array_equal(other.predict(x[:15]),isolated.PressureLADModel.load(path).predict(x[:15]))
    passed.append('worker_unregistered_dynamic_module_pickles_only_ordinary_state')
    assert np.array_equal(other.predict(x[:15]),other.predict(x[:15],np.full((15,2),np.nan)))
    passed.append('no_parent_function_or_parent_residual_dependency')
    result=dict(status='PASS',checks=passed,count=len(passed),official_training_started=False,
      fit_predict_never_called=True,synthetic_IRLS_update_only=True,
      source_sha256=hashlib.sha256((ROOT/'pressure_lad_child.py').read_bytes()).hexdigest(),
      synthetic_descent=trace)
    (ROOT/'CHILD_TEST_REPORT.json').write_text(json.dumps(result,indent=2)+'\n','utf-8');print(json.dumps(result,indent=2))

if __name__=='__main__':run()
