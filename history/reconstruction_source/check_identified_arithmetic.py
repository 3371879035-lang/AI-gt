"""Test original arithmetic conventions at the identified seed, using labels only."""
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
import json,time,joblib


class ArithmeticCubic(WhitenedCubicPursuit):
    def __init__(self,norm_epsilon=0.,energy_epsilon=0.,denominator_epsilon=0.,
                 column_epsilon=0.,start_epsilon=0.,projection_solver='solve',**kwargs):
        super().__init__(**kwargs)
        self.norm_epsilon=norm_epsilon;self.energy_epsilon=energy_epsilon
        self.denominator_epsilon=denominator_epsilon;self.column_epsilon=column_epsilon
        self.start_epsilon=start_epsilon;self.projection_solver=projection_solver

    def fit(self,x,residual,time,iron,stages=3):
        self.time,self.iron=deepcopy(time),deepcopy(iron)
        self.scaler=StandardScaler().fit(self.raw(x))
        z=np.clip(self.scaler.transform(self.raw(x)),-3,3)
        values,vectors=np.linalg.eigh(z.T@z/len(z))
        self.rotation=(vectors/np.sqrt(.2+.8*np.maximum(values,0)))@vectors.T
        z=z@self.rotation;lower=np.c_[np.ones(len(z)),z]
        gram=lower.T@lower+.01*np.eye(lower.shape[1])
        if self.projection_solver=='solve': inverse=np.linalg.solve(gram,lower.T)
        elif self.projection_solver=='inverse': inverse=np.linalg.inv(gram)@lower.T
        elif self.projection_solver=='cholesky':
            from scipy.linalg import cho_factor,cho_solve
            inverse=cho_solve(cho_factor(gram),lower.T)
        target=np.asarray(residual)-np.mean(residual);r=target.copy()
        rng=np.random.default_rng(self.seed)
        self.components=[];self.diagnostics=[];self.start_diagnostics=[];columns=[]
        for stage in range(stages):
            energy=r@r+self.energy_epsilon
            def objective(v):
                norm=np.linalg.norm(v)+self.norm_epsilon;u=v/norm;t=z@u
                g=t**3;g-=lower@(inverse@g)
                num,den=r@g,g@g+self.denominator_epsilon
                jac=3*t[:,None]**2*z;jac-=lower@(inverse@jac)
                grad=-2*num/den*(jac.T@r-num/den*(jac.T@g))/energy
                return -num*num/(den*energy),(grad-u*(u@grad))/norm
            starts=rng.normal(size=(3,z.shape[1]))
            starts/=np.linalg.norm(starts,axis=1)[:,None]+self.start_epsilon
            fits=[minimize(objective,initial,jac=True,method='L-BFGS-B',
                  options=dict(maxiter=25,ftol=1e-8,gtol=1e-6,maxcor=10)) for initial in starts]
            self.start_diagnostics.append([dict(objective=float(f.fun),iterations=int(f.nit),success=bool(f.success)) for f in fits])
            f=min(fits,key=lambda f:f.fun)
            u=f.x/(np.linalg.norm(f.x)+self.norm_epsilon)
            raw=(z@u)**3;projection=inverse@raw;column=raw-lower@projection
            scale=column.std()+self.column_epsilon;column/=scale
            self.components.append((u,projection,scale));columns.append(column)
            self.diagnostics.append(dict(stage=stage,training_direction_objective=float(f.fun),
                                         iterations=int(f.nit),success=bool(f.success)))
            a=np.column_stack(columns)
            co=np.linalg.solve(a.T@a+1000*np.eye(len(columns)),a.T@target)
            r=target-a@co
        self.coef=np.linalg.solve(a.T@a+3000*np.eye(stages),a.T@target)
        return self


_context=None
LOSSES=np.array([-.00687112949424888,-.0056010756433956315,-.005601248242939457])
def fit(config):
    global _context
    training_only()
    if _context is None:
        base=load_base();_context=base,np.log(Y[:,1]/base.predict(X)[:,1])
    base,target=_context
    model=ArithmeticCubic(seed=170104,layout='native_response_time_iron',**config).fit(X,target,base.base.time,base.base.iron)
    errors=np.array([d['training_direction_objective'] for d in model.diagnostics])-LOSSES
    return dict(configuration=config,diagnostics=model.diagnostics,log_errors=errors.tolist(),
                max_log_error=float(np.max(np.abs(errors)))),model


if __name__=='__main__':
    out=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/arithmetic_checks');out.mkdir()
    configs=[{}]
    for field in ['norm_epsilon','start_epsilon','energy_epsilon','denominator_epsilon','column_epsilon']:
        for epsilon in [1e-12,1e-8]:configs.append({field:epsilon})
    configs += [dict(norm_epsilon=e,start_epsilon=e,energy_epsilon=e,denominator_epsilon=e,column_epsilon=e) for e in [1e-12,1e-8]]
    configs += [dict(projection_solver=s) for s in ['inverse','cholesky']]
    from check_identified_arithmetic import fit
    started=time.time();saved=[]
    for index,(row,model) in enumerate(Parallel(n_jobs=3)(delayed(fit)(c) for c in configs)):
        directory=out/f'candidate_{index:02d}';directory.mkdir();joblib.dump(model,directory/'cubic.joblib',compress=3)
        (directory/'training.json').write_text(json.dumps(row,indent=2),'utf-8')
        saved.append(dict(row,directory=str(directory)))
    (out/'completed.json').write_text(json.dumps(dict(total=len(saved),seconds=time.time()-started,retained=saved,
        reference_csv_read=False,recovered_directions_used=False),indent=2),'utf-8')
    print(json.dumps([dict(config=r['configuration'],errors=r['log_errors'],iterations=[d['iterations'] for d in r['diagnostics']]) for r in saved],indent=2),flush=True)
