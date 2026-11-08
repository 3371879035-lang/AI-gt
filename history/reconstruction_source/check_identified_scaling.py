"""Check standard-deviation arithmetic at the identified training initialization."""
import runtime
from runtime import X,Y,load_base
from rng_state_recovery import training_only
from trace_cubic import TraceCubicPursuit
from sklearn.preprocessing import StandardScaler
from copy import deepcopy
from pathlib import Path
from joblib import Parallel,delayed
import argparse,json,joblib,time
import numpy as np


class ScaleConventionCubic(TraceCubicPursuit):
    def __init__(self,coordinate_scale_epsilon=0.,coordinate_rule='std',**kwargs):
        super().__init__(**kwargs);self.coordinate_scale_epsilon=coordinate_scale_epsilon
        self.coordinate_rule=coordinate_rule
    def scale_values(self):
        if getattr(self,'coordinate_rule','std')=='variance':
            return np.sqrt(self.scaler.var_+self.coordinate_scale_epsilon)
        return self.scaler.scale_+self.coordinate_scale_epsilon
    def coordinates(self,x):
        z=(self.raw(x)-self.scaler.mean_)/self.scale_values()
        return np.clip(z,-3,3)@self.rotation
    def fit(self,x,residual,time,iron,stages=3):
        self.time,self.iron=deepcopy(time),deepcopy(iron)
        self.scaler=StandardScaler().fit(self.raw(x))
        z=np.clip((self.raw(x)-self.scaler.mean_)/self.scale_values(),-3,3)
        values,vectors=np.linalg.eigh(z.T@z/len(z))
        self.rotation=(vectors/np.sqrt(.2+.8*np.maximum(values,0)))@vectors.T
        return super().fit(x,residual,time,iron,stages)


_context=None
LOSSES=np.array([-.00687112949424888,-.0056010756433956315,-.005601248242939457])
def fit(config):
    global _context
    training_only()
    if _context is None:
        base=load_base();_context=base,np.log(Y[:,1]/base.predict(X)[:,1])
    base,target=_context
    model=ScaleConventionCubic(**config).fit(X,target,base.base.time,base.base.iron)
    errors=np.array([d['training_direction_objective'] for d in model.diagnostics])-LOSSES
    return dict(configuration=config,diagnostics=model.diagnostics,log_errors=errors.tolist(),
                max_log_error=float(np.max(np.abs(errors)))),model


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--variance',action='store_true');args=parser.parse_args()
    name='variance_checks' if args.variance else 'scaling_checks'
    out=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102')/name;out.mkdir()
    configs=[dict(seed=170104,layout='native_response_time_iron',normalize_starts=True,
                  projection_alpha=.01,direction_alpha=1000.,maxiter=25,ftol=1e-8,gtol=1e-6,
                  coordinate_scale_epsilon=epsilon,coordinate_rule='variance' if args.variance else 'std')
             for epsilon in [0.,1e-12,1e-10,1e-9,1e-8,1e-7]]
    from check_identified_scaling import fit
    started=time.time();saved=[]
    for index,(row,model) in enumerate(Parallel(n_jobs=3)(delayed(fit)(config) for config in configs)):
        directory=out/f'candidate_{index:02d}';directory.mkdir();joblib.dump(model,directory/'cubic.joblib',compress=3)
        (directory/'training.json').write_text(json.dumps(row,indent=2),'utf-8')
        saved.append(dict(row,directory=str(directory)))
    (out/'completed.json').write_text(json.dumps(dict(total=len(saved),seconds=time.time()-started,retained=saved,
        reference_csv_read=False,recovered_directions_used=False),indent=2),'utf-8')
    print(json.dumps([dict(epsilon=r['configuration']['coordinate_scale_epsilon'],errors=r['log_errors'],
                          iterations=[d['iterations'] for d in r['diagnostics']]) for r in saved],indent=2),flush=True)
