"""Fixed-seed checks of projection evaluation and residual-gradient arithmetic."""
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


class ProjectionCubic(WhitenedCubicPursuit):
    def __init__(self,projection_evaluation='operator',gradient_evaluation='matrix',**kwargs):
        super().__init__(**kwargs)
        self.projection_evaluation=projection_evaluation;self.gradient_evaluation=gradient_evaluation
    def fit(self,x,residual,time,iron,stages=3):
        self.time,self.iron=deepcopy(time),deepcopy(iron)
        self.scaler=StandardScaler().fit(self.raw(x))
        z0=np.clip(self.scaler.transform(self.raw(x)),-3,3)
        covariance=z0.T@z0/len(z0) if self.covariance_mode=='raw_n' else np.cov(z0,rowvar=False,bias=self.covariance_mode=='centered_n')
        values,vectors=np.linalg.eigh(covariance)
        self.rotation=(vectors/np.sqrt(.2+.8*np.maximum(values,0)))@vectors.T
        z=z0@self.rotation;lower=np.c_[np.ones(len(z)),z]
        gram=lower.T@lower+.01*np.eye(lower.shape[1]);inverse=np.linalg.solve(gram,lower.T)
        def project(a):
            if self.projection_evaluation=='solve':return np.linalg.solve(gram,lower.T@a)
            return inverse@a
        target=np.asarray(residual)-np.mean(residual);r=target.copy()
        rng=np.random.default_rng(170104);self.components=[];self.diagnostics=[];columns=[]
        self.start_diagnostics=[]
        for stage in range(stages):
            energy=r@r
            def objective(v):
                norm=np.linalg.norm(v);u=v/norm;t=z@u
                raw=t**3;g=raw-lower@project(raw);num,den=r@g,g@g
                if self.gradient_evaluation=='matrix':
                    jac=3*t[:,None]**2*z;jac-=lower@project(jac)
                    base=jac.T@r-num/den*(jac.T@g)
                elif self.gradient_evaluation=='combined':
                    w=r-num/den*g;w-=lower@project(w)
                    base=z.T@(3*t*t*w)
                elif self.gradient_evaluation=='separate':
                    rp=r-lower@project(r);gp=g-lower@project(g)
                    base=z.T@(3*t*t*(rp-num/den*gp))
                elif self.gradient_evaluation=='matrix_combined':
                    jac=3*t[:,None]**2*z;jac-=lower@project(jac)
                    base=jac.T@(r-num/den*g)
                grad=-2*num/den/energy*base
                return -num*num/(den*energy),(grad-u*(u@grad))/norm
            starts=rng.normal(size=(3,z.shape[1]));starts/=np.linalg.norm(starts,axis=1)[:,None]
            fits=[minimize(objective,v,jac=True,method='L-BFGS-B',options=dict(maxiter=25,ftol=1e-8,gtol=1e-6)) for v in starts]
            f=min(fits,key=lambda f:f.fun);u=f.x/np.linalg.norm(f.x)
            raw=(z@u)**3;projection=project(raw);column=raw-lower@projection;scale=column.std();column/=scale
            self.components.append((u,projection,scale));columns.append(column)
            self.diagnostics.append(dict(stage=stage,training_direction_objective=float(f.fun),iterations=int(f.nit),success=bool(f.success),parameter_norm=float(np.linalg.norm(f.x))))
            self.start_diagnostics.append([dict(objective=float(f.fun),iterations=int(f.nit)) for f in fits])
            a=np.column_stack(columns);co=np.linalg.solve(a.T@a+1000*np.eye(stage+1),a.T@target);r=target-a@co
        self.coef=np.linalg.solve(a.T@a+3000*np.eye(stages),a.T@target)
        return self


_context=None
def fit(config):
    global _context
    training_only()
    if _context is None:
        base=load_base();_context=base,np.log(Y[:,1]/base.predict(X)[:,1])
    base,target=_context
    model=ProjectionCubic(layout='native_response_time_iron',**config).fit(X,target,base.base.time,base.base.iron)
    errors=np.array([v['training_direction_objective'] for v in model.diagnostics])-[-.00687112949424888,-.0056010756433956315,-.005601248242939457]
    return dict(configuration=config,diagnostics=model.diagnostics,log_errors=errors.tolist(),max_log_error=float(abs(errors).max())),model

if __name__=='__main__':
    out=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/remaining_diagnosis/projection_checks');out.mkdir()
    configs=[dict(projection_evaluation=p,gradient_evaluation=g) for p in ['operator','solve'] for g in ['matrix','combined','separate','matrix_combined']]
    configs += [dict(covariance_mode=c) for c in ['centered_n','centered_n_minus_1']]
    from check_identified_projection import fit
    started=time.time();saved=[]
    for index,(row,model) in enumerate(Parallel(n_jobs=3)(delayed(fit)(c) for c in configs)):
        directory=out/f'candidate_{index:02d}';directory.mkdir();joblib.dump(model,directory/'cubic.joblib',compress=3)
        (directory/'training.json').write_text(json.dumps(row,indent=2),'utf-8');saved.append(dict(row,directory=str(directory)))
    (out/'completed.json').write_text(json.dumps(dict(seconds=time.time()-started,retained=saved),indent=2),'utf-8')
    print(json.dumps([dict(config=r['configuration'],errors=r['log_errors'],norms=[d['parameter_norm'] for d in r['diagnostics']]) for r in saved],indent=2),flush=True)
