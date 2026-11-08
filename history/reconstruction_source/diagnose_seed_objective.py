"""Inspect objective arithmetic at the recovered seed, using training labels."""
import runtime
from rng_state_recovery import training_only,trace
from fast_trace_screen import geometry
from pathlib import Path
import numpy as np
import json

if __name__=='__main__':
    training_only();z,lower,inverse,r,_,energy=geometry('native_response_time_iron')
    initial=np.random.default_rng(170104).normal(size=12);initial/=np.linalg.norm(initial)
    _,fit=trace(initial,exact=True,maxiter=17)
    u=fit.x/np.linalg.norm(fit.x);g=(z@u)**3;g-=lower@(inverse@g)
    num=float(r@g);den=float(g@g);recorded=-.00687112949424888
    rows=[]
    for denominator_eps in [0.,1e-12,1e-10,1e-8,1e-6]:
        for energy_eps in [0.,1e-8]:
            value=-num*num/((den+denominator_eps)*(energy+energy_eps))
            rows.append(dict(denominator_eps=denominator_eps,energy_eps=energy_eps,
                             objective=value,error=value-recorded))
    rows.sort(key=lambda row:abs(row['error']))
    rp=r-lower@(inverse@r)
    projected_value=-float(rp@g)**2/(den*energy)
    report=dict(raw_column_energy=den,residual_energy=energy,final_parameter_norm=float(np.linalg.norm(fit.x)),
                projected_residual_numerator_objective=projected_value,
                projected_residual_numerator_error=projected_value-recorded,
                epsilon_implied_if_denominator_only=-num*num/(recorded*energy)-den,comparisons=rows)
    out=Path('D:/AI钢铁/C17_rebuild/endpoint_method_diagnosis_20261102/objective_arithmetic.json')
    out.write_text(json.dumps(report,indent=2),'utf-8');print(json.dumps(report,indent=2),flush=True)
