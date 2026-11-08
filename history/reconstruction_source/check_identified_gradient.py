"""Compare a few remaining derivative conventions at the identified seed."""
import runtime
from runtime import X,Y,load_base
from rng_state_recovery import training_only
from whitened_cubic import WhitenedCubicPursuit
from pathlib import Path
from joblib import Parallel,delayed
import json,joblib,itertools,time
import numpy as np

_context=None
LOSSES=np.array([-.00687112949424888,-.0056010756433956315,-.005601248242939457])

def fit(config):
    global _context
    training_only()
    if _context is None:
        base=load_base();_context=base,np.log(Y[:,1]/base.predict(X)[:,1])
    base,target=_context
    q=WhitenedCubicPursuit(**config).fit(X,target,base.base.time,base.base.iron)
    errors=np.array([d['training_direction_objective'] for d in q.diagnostics])-LOSSES
    return dict(configuration=config,diagnostics=q.diagnostics,log_errors=errors.tolist(),
                max_log_error=float(np.max(np.abs(errors)))),q

if __name__=='__main__':
    out=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/gradient_checks');out.mkdir()
    configs=[dict(seed=170104,layout='native_response_time_iron',normalize_starts=True,
                  projection_alpha=.01,direction_alpha=1000.,maxiter=25,ftol=1e-8,gtol=1e-6,
                  gradient_formula=gradient,parameterization=parameterization)
             for gradient,parameterization in itertools.product(['projected','orthogonal_formula'],['unit','raw','unit_tangent'])]
    configs += [dict(seed=170104,layout='native_response_time_iron',normalize_starts=True,
                     projection_alpha=.01,direction_alpha=1000.,maxiter=25,ftol=1e-8,gtol=1e-6,
                     jacobian=jac) for jac in [None,'3-point']]
    from check_identified_gradient import fit
    started=time.time();saved=[]
    for index,(row,model) in enumerate(Parallel(n_jobs=4)(delayed(fit)(config) for config in configs)):
        directory=out/f'candidate_{index:02d}';directory.mkdir()
        joblib.dump(model,directory/'cubic.joblib',compress=3)
        (directory/'training.json').write_text(json.dumps(row,indent=2),'utf-8')
        saved.append(dict(row,directory=str(directory)))
    report=dict(total=len(saved),seconds=time.time()-started,retained=saved,
                reference_csv_read=False,recovered_directions_used=False)
    (out/'completed.json').write_text(json.dumps(report,indent=2),'utf-8')
    print(json.dumps(report,indent=2),flush=True)
