"""Recompute plausible cached/log residual conventions using training data only."""
import runtime
from runtime import X,Y,load_base
from rng_state_recovery import training_only
from check_identified_formula import FormulaCubic
from pathlib import Path
from joblib import Parallel,delayed
import numpy as np
import json,joblib,time

LOSSES=np.array([-.00687112949424888,-.0056010756433956315,-.005601248242939457])
_context=None

def fit(config):
    global _context
    training_only()
    if _context is None:
        base=load_base();_context=base,base.predict(X)[:,1]
    base,pred=_context
    label=Y[:,1]
    mode=config['mode']
    if mode=='subtract_logs': residual=np.log(label)-np.log(pred)
    elif mode=='log1p': residual=np.log1p((label-pred)/pred)
    elif mode=='add_epsilon':
        e=config['epsilon'];residual=np.log((label+e)/(pred+e))
    elif mode=='prediction_round': residual=np.log(label/np.round(pred,config['decimals']))
    elif mode=='label_round': residual=np.log(np.round(label,config['decimals'])/pred)
    elif mode=='prediction_float32': residual=np.log(label/pred.astype(np.float32).astype(float))
    else: raise ValueError(mode)
    model=FormulaCubic(layout='native_response_time_iron').fit(X,residual,base.base.time,base.base.iron)
    errors=np.array([d['training_direction_objective'] for d in model.diagnostics])-LOSSES
    return dict(configuration=config,diagnostics=model.diagnostics,log_errors=errors.tolist(),max_log_error=float(abs(errors).max())),model

if __name__=='__main__':
    out=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/residual_conventions');out.mkdir()
    configs=[dict(mode='subtract_logs'),dict(mode='log1p')]
    configs += [dict(mode='add_epsilon',epsilon=e) for e in [1e-8,1e-6,1e-5]]
    configs += [dict(mode=m,decimals=d) for m in ['prediction_round','label_round'] for d in [6,8,10]]
    configs += [dict(mode='prediction_float32')]
    from check_training_residual_conventions import fit
    started=time.time();saved=[]
    for index,(record,model) in enumerate(Parallel(n_jobs=3)(delayed(fit)(c) for c in configs)):
        directory=out/f'candidate_{index:02d}';directory.mkdir()
        joblib.dump(model,directory/'cubic.joblib',compress=3)
        (directory/'training.json').write_text(json.dumps(record,indent=2),'utf-8')
        saved.append(dict(record,directory=str(directory)))
    (out/'completed.json').write_text(json.dumps(dict(seconds=time.time()-started,retained=saved,
        reference_csv_read=False,recovered_directions_used=False),indent=2),'utf-8')
    print(json.dumps([dict(configuration=r['configuration'],errors=r['log_errors']) for r in saved],indent=2))
