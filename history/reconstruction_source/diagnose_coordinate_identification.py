"""Test whether an objective trace identifies the original coordinate convention."""
import runtime
from rng_state_recovery import training_only
from fast_trace_screen import geometry
from pathlib import Path
from scipy.optimize import minimize
import json
import numpy as np


def run(z,r,initial):
    lower=np.c_[np.ones(len(z)),z]
    inverse=np.linalg.solve(lower.T@lower+.01*np.eye(lower.shape[1]),lower.T)
    energy=r@r
    def objective(v):
        norm=np.linalg.norm(v);u=v/norm;t=z@u
        g=t**3;g-=lower@(inverse@g)
        numerator,denominator=r@g,g@g
        jac=3*t[:,None]**2*z;jac-=lower@(inverse@jac)
        gradient=-2*numerator/denominator/energy*(jac.T@r-numerator/denominator*(jac.T@g))
        return -numerator*numerator/(denominator*energy),(gradient-u*(u@gradient))/norm
    trace=[]
    fit=minimize(objective,initial,jac=True,method='L-BFGS-B',
                 callback=lambda v:trace.append(float(objective(v)[0])),
                 options=dict(maxiter=25,ftol=0.,gtol=0.))
    u=fit.x/np.linalg.norm(fit.x);g=(z@u)**3;g-=lower@(inverse@g);g/=g.std()
    if r@g<0:g=-g
    return dict(initial_objective=float(objective(initial)[0]),objective_at_17=trace[16],
                objective_final=float(fit.fun),iterations=int(fit.nit)),g


if __name__=='__main__':
    training_only()
    z,_,_,r,_,_=geometry('native_response_time_iron')
    # Orthogonal coordinates span exactly the same cubic model family.
    _,q=np.linalg.eigh(z.T@z/len(z))
    initial=np.random.default_rng(1701).normal(size=12)
    initial/=np.linalg.norm(initial)
    original,g0=run(z,r,initial)
    equivalent,g1=run(z@q,r,q.T@initial)
    same_seed,g2=run(z@q,r,initial)
    report=dict(rows=len(z),columns=z.shape[1],reference_csv_read=False,
        reconstructed_coordinates=original,rotated_coordinates_same_physical_start=equivalent,
        rotated_coordinates_same_seed_numbers=same_seed,
        equivalent_start_projection_max_difference=float(np.max(np.abs(z@initial-(z@q)@(q.T@initial)))),
        equivalent_final_training_column_max_difference=float(np.max(np.abs(g0-g1))),
        same_seed_final_training_column_max_difference=float(np.max(np.abs(g0-g2))),
        interpretation='Coordinate convention and seed must be identified together. Equal model spaces or near-equal scalar losses do not identify the finite-step initialization.')
    out=Path('D:/AI钢铁/C17_rebuild/initialization_recovery_20261102/coordinate_identification.json')
    out.write_text(json.dumps(report,indent=2),'utf-8')
    print(json.dumps(report,indent=2),flush=True)
