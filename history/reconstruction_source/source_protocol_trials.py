"""Test R16-derived training conventions using labels and historical logs only."""
import runtime
from runtime import X, Y, load_base
from trace_cubic import TraceCubicPursuit
from copy import deepcopy
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
import itertools
import json
import joblib
import numpy as np
import sys
import time

LOSSES=np.array([-.00687112949424888,-.0056010756433956315,-.005601248242939457])


class SourceProtocolCubic(TraceCubicPursuit):
    def __init__(self,input_clip=3.,**kwargs):
        super().__init__(**kwargs)
        self.input_clip=input_clip

    def coordinates(self,x):
        return np.clip(self.scaler.transform(self.raw(x)),-self.input_clip,self.input_clip)@self.rotation

    def fit(self,x,residual,time,iron,stages=3):
        self.time,self.iron=deepcopy(time),deepcopy(iron)
        self.scaler=StandardScaler().fit(self.raw(x))
        z=np.clip(self.scaler.transform(self.raw(x)),-self.input_clip,self.input_clip)
        values,vectors=np.linalg.eigh(z.T@z/len(z))
        self.rotation=(vectors/np.sqrt(.2+.8*np.maximum(values,0)))@vectors.T
        return super().fit(x,residual,time,iron,stages)


_context=None


def fit_one(config):
    global _context
    if _context is None:
        def training_access(event,args):
            if event=='open' and isinstance(args[0],str) and Path(args[0]).name in {
                'reference_c17.csv','round17_research_predictions.csv',
                'c17_cubic_tensor_recovery.npz','recovered_directions.npz'}:
                raise RuntimeError('Forbidden training input: '+args[0])
        sys.addaudithook(training_access)
        base=load_base()
        _context=base,np.log(Y[:,1]/base.predict(X)[:,1])
    base,target=_context
    model=SourceProtocolCubic(**config).fit(X,target,base.base.time,base.base.iron)
    errors=np.array([d['training_direction_objective'] for d in model.diagnostics])-LOSSES
    row=dict(configuration=config,diagnostics=model.diagnostics,log_errors=errors.tolist(),
             max_log_error=float(np.abs(errors).max()),
             iteration_match=[d['iterations'] for d in model.diagnostics]==[17,25,23],
             status_match=[d['success'] for d in model.diagnostics]==[True,False,True])
    return row,model


if __name__=='__main__':
    out=Path('D:/AI钢铁/C17_rebuild/source_inference_20261102/protocol_trials')
    out.mkdir(parents=True,exist_ok=True)
    seeds=[17,42,617,1731,58237,160031,164917,170031,174917,170731,20261031,20261101]
    protocols=[(1e-9,1e-5),(1e-9,1e-6),(1e-12,1e-7)]
    configs=[dict(seed=seed,layout='native_response_time_iron',input_clip=clip,
                  normalize_starts=normalized,start_layout=starts,parameterization=parameterization,
                  projection_alpha=.01,direction_alpha=1000.,ftol=ftol,gtol=gtol,maxiter=25)
             for seed,clip,normalized,starts,parameterization,(ftol,gtol) in itertools.product(
                 seeds,[3.,4.],[False,True],['rows','columns','all_columns'],['unit','raw'],protocols)]
    from source_protocol_trials import fit_one
    started=time.time(); rows=[]; retained=[]
    for index,(row,model) in enumerate(Parallel(n_jobs=4,return_as='generator_unordered',batch_size=8,max_nbytes=None)(
            delayed(fit_one)(config) for config in configs),1):
        rows.append(row);retained.append((row,model))
        retained.sort(key=lambda pair:pair[0]['max_log_error']);retained=retained[:12]
        if index%128==0: print('TRAINED',index,'/',len(configs),'best_log_error',retained[0][0]['max_log_error'],flush=True)
    rows.sort(key=lambda row:row['max_log_error'])
    (out/'training_trials.json').write_text(json.dumps(rows,indent=2),'utf-8')
    saved=[]
    for index,(row,model) in enumerate(retained):
        directory=out/f'candidate_{index:02d}';directory.mkdir()
        joblib.dump(model,directory/'cubic.joblib',compress=3)
        (directory/'training.json').write_text(json.dumps(row,indent=2),'utf-8')
        saved.append(dict(row,directory=str(directory)))
    record=dict(total=len(rows),seconds=time.time()-started,retained=saved,
                selection='Historical training objectives only; no reference predictions read',
                input_source='R16 lowrank16.py response coordinates and shrinkage whitening',
                source_seeds=[42,617,1731,58237,160031,164917,170731,20261031,20261101],
                inferred_seeds=[17,170031,174917])
    (out/'completed.json').write_text(json.dumps(record,indent=2),'utf-8')
    print('COMPLETE',len(rows),'seconds',record['seconds'],'best',json.dumps(saved[0]),flush=True)
