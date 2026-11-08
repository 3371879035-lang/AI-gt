"""Fixed-seed label-only checks of projection and per-stage centering."""
import runtime
from runtime import X,Y,load_base
from rng_state_recovery import training_only
from whitened_cubic import WhitenedCubicPursuit
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
from copy import deepcopy
from pathlib import Path
from joblib import Parallel,delayed
import numpy as np
import json,joblib,time

class CenteredPursuit(WhitenedCubicPursuit):
    def __init__(self,center_columns=False,center_residual=False,stage_intercept=False,
                 final_center=False,**kwargs):
        super().__init__(**kwargs)
        self.center_columns=center_columns;self.center_residual=center_residual
        self.stage_intercept=stage_intercept;self.final_center=final_center
    def fit(self,x,residual,time,iron):
        self.time,self.iron=deepcopy(time),deepcopy(iron)
        self.scaler=StandardScaler().fit(self.raw(x))
        z=np.clip(self.scaler.transform(self.raw(x)),-3,3)
        values,vectors=np.linalg.eigh(z.T@z/len(z))
        self.rotation=(vectors/np.sqrt(.2+.8*np.maximum(values,0)))@vectors.T
        z=z@self.rotation;low=np.c_[np.ones(len(z)),z]
        penalty=.01*np.eye(low.shape[1])
        if not self.penalize_intercept:penalty[0,0]=0
        inv=np.linalg.solve(low.T@low+penalty,low.T)
        target=np.asarray(residual)-np.mean(residual);r=target.copy()
        rng=np.random.default_rng(170104)
        self.components=[];self.column_means=[];self.diagnostics=[];columns=[]
        for stage in range(3):
            energy=r@r
            def objective(v):
                norm=np.linalg.norm(v);u=v/norm;t=z@u
                raw=t**3;g=raw-low@(inv@raw)
                jac=3*t[:,None]**2*z;jac-=low@(inv@jac)
                if self.center_columns:g-=g.mean();jac-=jac.mean(0)
                num,den=r@g,g@g
                grad=-2*num/den/energy*(jac.T@r-num/den*(jac.T@g))
                return -num*num/(den*energy),(grad-u*(u@grad))/norm
            starts=rng.normal(size=(3,z.shape[1]));starts/=np.linalg.norm(starts,axis=1)[:,None]
            fits=[minimize(objective,v,jac=True,method='L-BFGS-B',options=dict(maxiter=25,ftol=1e-8,gtol=1e-6)) for v in starts]
            f=min(fits,key=lambda f:f.fun);u=f.x/np.linalg.norm(f.x)
            raw=(z@u)**3;projection=inv@raw;col=raw-low@projection
            mean=col.mean() if self.center_columns else 0.
            col-=mean;scale=col.std();col/=scale
            self.components.append((u,projection,scale));self.column_means.append(mean/scale);columns.append(col)
            self.diagnostics.append(dict(stage=stage,training_direction_objective=float(f.fun),iterations=int(f.nit),success=bool(f.success)))
            a=np.column_stack(columns)
            ac=a-a.mean(0) if self.stage_intercept else a
            co=np.linalg.solve(ac.T@ac+1000*np.eye(stage+1),ac.T@target)
            r=target-ac@co
            if self.center_residual:r-=r.mean()
        self.final_mean=a.mean(0) if self.final_center else np.zeros(3)
        a=a-self.final_mean
        self.coef=np.linalg.solve(a.T@a+3000*np.eye(3),a.T@target)
        return self
    def design(self,x):
        return super().design(x)-np.asarray(self.column_means)-self.final_mean

_context=None
def fit(config):
    global _context
    training_only()
    if _context is None:
        base=load_base();_context=base,np.log(Y[:,1]/base.predict(X)[:,1])
    base,target=_context
    model=CenteredPursuit(layout='native_response_time_iron',**config).fit(X,target,base.base.time,base.base.iron)
    errors=np.array([d['training_direction_objective'] for d in model.diagnostics])-[-.00687112949424888,-.0056010756433956315,-.005601248242939457]
    return dict(configuration=config,diagnostics=model.diagnostics,log_errors=errors.tolist(),max_log_error=float(abs(errors).max())),model

if __name__=='__main__':
    out=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/pursuit_centering');out.mkdir()
    configs=[dict(penalize_intercept=False),dict(center_columns=True),dict(center_residual=True),
             dict(stage_intercept=True),dict(final_center=True),
             dict(center_columns=True,center_residual=True),
             dict(stage_intercept=True,final_center=True),
             dict(penalize_intercept=False,center_columns=True,center_residual=True,final_center=True)]
    from check_pursuit_centering import fit
    started=time.time();saved=[]
    for index,(record,model) in enumerate(Parallel(n_jobs=3)(delayed(fit)(c) for c in configs)):
        directory=out/f'candidate_{index:02d}';directory.mkdir()
        joblib.dump(model,directory/'cubic.joblib',compress=3)
        (directory/'training.json').write_text(json.dumps(record,indent=2),'utf-8')
        saved.append(dict(record,directory=str(directory)))
    (out/'completed.json').write_text(json.dumps(dict(seconds=time.time()-started,retained=saved,
        reference_csv_read=False,recovered_directions_used=False),indent=2),'utf-8')
    print(json.dumps([dict(configuration=r['configuration'],errors=r['log_errors']) for r in saved],indent=2))
