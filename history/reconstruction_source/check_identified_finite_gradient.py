"""Check finite-gradient conventions at the identified seed; training labels only."""
import runtime
from check_identified_gradient import fit
from pathlib import Path
from joblib import Parallel,delayed
import json,joblib,time

if __name__=='__main__':
    out=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/remaining_diagnosis/finite_gradient_checks');out.mkdir()
    configs=[dict(seed=170104,layout='native_response_time_iron',normalize_starts=True,
                  projection_alpha=.01,direction_alpha=1000.,maxiter=25,ftol=1e-8,gtol=1e-6,
                  jacobian=jac,numerical_step=step) for jac,step in [('2-point',None),('2-point',1e-6),('2-point',1e-7),('3-point',1e-4),('3-point',1e-5),('3-point',1e-6)]]
    saved=[];started=time.time()
    for index,(row,model) in enumerate(Parallel(n_jobs=3)(delayed(fit)(c) for c in configs)):
        directory=out/f'candidate_{index:02d}';directory.mkdir();joblib.dump(model,directory/'cubic.joblib',compress=3)
        (directory/'training.json').write_text(json.dumps(row,indent=2),'utf-8');saved.append(dict(row,directory=str(directory)))
    (out/'completed.json').write_text(json.dumps(dict(seconds=time.time()-started,retained=saved),indent=2),'utf-8')
    print(json.dumps([dict(config=r['configuration'],errors=r['log_errors']) for r in saved],indent=2),flush=True)
