import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import json,pathlib,types
import numpy as np
from service_model_v2 import signed_component_time,checked_final,solve_control,ServiceModel
from teacher_adapter import STORE,DATA
from common_exclusion import normalized_lad_objective
import torch
negative=np.array([[-3.,-7.],[4.,9.],[5.,10.]])
assert (checked_final(np.ones(2),negative)>0).all()
for bad in (np.array([[-9.],[-2.],[1.]]),np.array([[np.nan],[4.],[5.]])):
    try:checked_final(np.ones(1),bad)
    except FloatingPointError:pass
    else:raise AssertionError('bad final accepted')
rng=np.random.default_rng(261003)
world=types.SimpleNamespace(mean_time=100.,rms=np.ones(32),beta=rng.normal(0,.001,32))
raw=rng.normal(size=(11,32));anchor=np.ones(11)*100
old=np.asarray(anchor)+world.mean_time*(raw/world.rms)@world.beta
new=signed_component_time(world,anchor,raw)
assert np.array_equal(new,old)
assert np.array_equal(checked_final(np.ones(11),np.array([new,new,new])),np.c_[np.ones(11),np.mean([old,old,old],axis=0)])
truth=100+rng.normal(0,3,48);anchor=np.column_stack([truth+5+rng.normal(size=48),truth-4+rng.normal(size=48),truth+2+rng.normal(size=48)])
raw=rng.normal(size=(48,3,32));fit=solve_control(anchor,raw,truth,'joint')
expected=fit['final_C_WMAPE']+.003/3*np.sum(fit['beta']**2)
assert abs(expected-fit['certificates'][0]['objective'])<1e-12
# Save path permits only resolved child files in explicit newroot inventories.
fake=ServiceModel.__new__(ServiceModel)
for bad in (STORE,DATA.parent/'artifacts',STORE.parent/'outside.pt'):
    try:fake.save(bad)
    except ValueError:pass
    else:raise AssertionError('external/root save path accepted')
report=dict(status='V2_SIGNED_COMPONENT_CONTRACT_PASS',negative_components_positive_final_accepted=True,nonpositive_final_rejected=True,NaN_rejected=True,
    original_positive_arithmetic_bitwise_equal=True,solver_objective_preserved=True,external_save_rejected=True,actual_cold_validation='pending actual v2 run',benefit_established=False)
(STORE/'V2_SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2),'utf-8');print(json.dumps(report))
