"""Test finite-difference stopping conventions against original training records."""
import runtime
from runtime import X,Y,load_base
from whitened_cubic import WhitenedCubicPursuit
from rng_state_recovery import training_only
from joblib import Parallel,delayed
from pathlib import Path
import itertools,json,joblib,time
import numpy as np

LOSSES=np.array([-.00687112949424888,-.0056010756433956315,-.005601248242939457])
_context=None


def fit_one(config):
    global _context
    training_only()
    if _context is None:
        base=load_base();_context=base,np.log(Y[:,1]/base.predict(X)[:,1])
    base,target=_context
    model=WhitenedCubicPursuit(**config).fit(X,target,base.base.time,base.base.iron)
    errors=np.array([d['training_direction_objective'] for d in model.diagnostics])-LOSSES
    return dict(configuration=config,diagnostics=model.diagnostics,log_errors=errors.tolist(),
                max_log_error=float(np.abs(errors).max()),
                iteration_match=[d['iterations'] for d in model.diagnostics]==[17,25,23],
                status_match=[d['success'] for d in model.diagnostics]==[True,False,True]),model


if __name__=='__main__':
    out=Path('D:/AI钢铁/C17_rebuild/numerical_stopping_20261102');out.mkdir()
    configs=[dict(seed=s,layout='native_response_time_iron',jacobian=j,numerical_step=e,
                  normalize_starts=n,projection_alpha=.01,direction_alpha=1000.,maxiter=25,
                  ftol=1e-9,gtol=g)
             for s,j,e,n,g in itertools.product([17,42,1701,1731,170031,170731,20261031],
                 [None,'2-point','3-point'],[1e-4,1e-6,1e-8,1e-10],[False,True],[1e-5,1e-6])]
    from numerical_stop_recovery import fit_one
    started=time.time();rows=[];retained=[]
    for index,(row,model) in enumerate(Parallel(n_jobs=4,batch_size=4,return_as='generator_unordered',max_nbytes=None)(
            delayed(fit_one)(config) for config in configs),1):
        rows.append(row);retained.append((row,model))
        retained.sort(key=lambda pair:pair[0]['max_log_error']);retained=retained[:12]
        if index%128==0:print('NUMERICAL',index,'/',len(configs),flush=True)
    (out/'training_trials.json').write_text(json.dumps(rows,indent=2),'utf-8')
    saved=[]
    for index,(row,model) in enumerate(retained):
        directory=out/f'candidate_{index:02d}';directory.mkdir();joblib.dump(model,directory/'cubic.joblib',compress=3)
        (directory/'training.json').write_text(json.dumps(row,indent=2),'utf-8');saved.append(dict(row,directory=str(directory)))
    report=dict(total=len(rows),retained=saved,seconds=time.time()-started,selection='Historical training logs only')
    (out/'completed.json').write_text(json.dumps(report,indent=2),'utf-8')
    print('COMPLETE',len(rows),'seconds',report['seconds'],'best',json.dumps(saved[0]),flush=True)
