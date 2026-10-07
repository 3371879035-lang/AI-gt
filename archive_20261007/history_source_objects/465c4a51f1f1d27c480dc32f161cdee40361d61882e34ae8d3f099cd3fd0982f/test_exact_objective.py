import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import json,pathlib
import numpy as np
from service_model import solve_control
from common_exclusion import normalized_lad_objective
import torch
torch.set_num_threads(1)
rng=np.random.default_rng(261003)
truth=100+rng.normal(0,3,48)
anchor=np.column_stack([truth+5+rng.normal(size=48),truth-4+rng.normal(size=48),truth+2+rng.normal(size=48)])
raw=rng.normal(size=(48,3,32))
out={}
for arm in ('joint','own','zero'):
    fitted=solve_control(anchor,raw,truth,arm)
    beta=fitted['beta'];rms=fitted['rms'];mean=fitted['mean_time']
    branch=anchor+mean*np.einsum('nwr,wr->nw',raw/rms,beta)
    risk=abs(branch.mean(1)-truth).sum()/truth.sum()
    objective=normalized_lad_objective(*[torch.tensor(v,dtype=torch.float64) for v in (anchor,raw,beta,rms)],mean,torch.tensor(truth), 'own' if arm=='own' else 'joint').item()
    assert abs(objective-fitted['optimized_objective'])<1e-12
    if arm=='joint':assert abs(fitted['certificates'][0]['objective']-objective)<1e-12
    if arm=='own':assert abs(np.mean([v['objective'] for v in fitted['certificates']])-objective)<1e-12
    out[arm]=dict(final_C_WMAPE=risk,objective=objective,lambda_l2=[v['lambda_l2'] for v in fitted['certificates']],converged=all(v['converged'] for v in fitted['certificates']))
assert out['joint']['objective']<=out['zero']['objective']+1e-7
assert out['joint']['objective']<= (solve_control(anchor,raw,truth,'own')['final_C_WMAPE']+solve_control(anchor,raw,truth,'own')['penalty'])+1e-7
pathlib.Path(__file__).with_name('EXACT_SOLVER_REPORT.json').write_text(json.dumps(dict(status='SYNTHETIC_EXACT_OBJECTIVE_PASS',arms=out,actual_graph=False,benefit_established=False),indent=2),'utf-8')
print(json.dumps(out))
