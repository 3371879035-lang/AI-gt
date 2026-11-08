"""Keep pursuit coordinates fixed; identify the original nuisance projection basis."""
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
import argparse,json,joblib,time

class NuisanceCubic(WhitenedCubicPursuit):
    projection_precision='float64'  # Original nine saved candidates used float64.
    gradient_precision='float64'
    def __init__(self,lower_mode='white',drop_duplicate=False,lower_intercept=True,projection_precision='float64',gradient_precision='float64',**kwargs):
        super().__init__(**kwargs)
        self.lower_mode=lower_mode;self.drop_duplicate=drop_duplicate;self.lower_intercept=lower_intercept
        self.projection_precision=projection_precision
        self.gradient_precision=gradient_precision
    def nuisance(self,x):
        raw=self.scaler.transform(self.raw(x))
        if self.lower_mode=='unclipped':low=raw
        else:
            low=np.clip(raw,-3,3)
            if self.lower_mode in ['white','white_standardized']:low=low@self.rotation
            if self.lower_mode=='white_standardized':low=(low-self.low_mean)/self.low_scale
        if self.drop_duplicate:low=np.delete(low,6,axis=1)
        low=np.c_[np.ones(len(x)),low] if self.lower_intercept else low
        return low.astype(np.float32) if self.projection_precision in ['lower_float32','native_float32'] else low
    def fit(self,x,residual,time,iron):
        self.time,self.iron=deepcopy(time),deepcopy(iron)
        self.scaler=StandardScaler().fit(self.raw(x))
        z=np.clip(self.scaler.transform(self.raw(x)),-3,3)
        vals,vecs=np.linalg.eigh(z.T@z/len(z))
        self.rotation=(vecs/np.sqrt(.2+.8*np.maximum(vals,0)))@vecs.T
        z=z@self.rotation;self.low_mean=z.mean(0);self.low_scale=z.std(0)
        low=self.nuisance(x);penalty=self.projection_alpha*np.eye(low.shape[1])
        if self.lower_intercept and not self.penalize_intercept:penalty[0,0]=0
        gram=low.T@low+penalty
        if self.projection_precision=='gram_float32':gram=gram.astype(np.float32).astype(float)
        if self.projection_precision=='native_float32':gram=gram.astype(np.float32)
        inverse=np.linalg.solve(gram,low.T)
        if self.projection_precision=='inverse_float32':inverse=inverse.astype(np.float32)
        target=np.asarray(residual)-np.mean(residual);r=target.copy();rng=np.random.default_rng(170104)
        self.components=[];self.diagnostics=[];columns=[]
        for stage in range(3):
            energy=r@r
            def objective(v):
                norm=np.linalg.norm(v);u=v/norm;t=z@u
                raw=t**3;g=raw-low@(inverse@raw);num,den=r@g,g@g
                jac=3*t[:,None]**2*z
                if self.gradient_precision=='raw_jacobian_float32':jac=jac.astype(np.float32).astype(float)
                jac-=low@(inverse@jac)
                if self.gradient_precision=='projected_jacobian_float32':jac=jac.astype(np.float32).astype(float)
                if self.gradient_precision=='dot_float32':
                    nr=jac.astype(np.float32).T@r.astype(np.float32)
                    ng=jac.astype(np.float32).T@g.astype(np.float32)
                else:nr,ng=jac.T@r,jac.T@g
                grad=-2*num/den/energy*(nr-num/den*ng)
                if self.gradient_precision=='pre_normalization_float32':grad=grad.astype(np.float32).astype(float)
                grad=(grad-u*(u@grad))/norm
                if self.gradient_precision=='returned_float32':grad=grad.astype(np.float32).astype(float)
                return -num*num/(den*energy),grad
            starts=rng.normal(size=(3,z.shape[1]));starts/=np.linalg.norm(starts,axis=1)[:,None]
            fits=[minimize(objective,v,jac=True,method='L-BFGS-B',options=dict(maxiter=25,ftol=1e-8,gtol=1e-6)) for v in starts]
            f=min(fits,key=lambda f:f.fun);u=f.x/np.linalg.norm(f.x)
            raw=(z@u)**3;projection=inverse@raw;col=raw-low@projection;scale=col.std();col/=scale
            self.components.append((u,projection,scale));columns.append(col)
            self.diagnostics.append(dict(stage=stage,training_direction_objective=float(f.fun),iterations=int(f.nit),success=bool(f.success)))
            a=np.column_stack(columns);co=np.linalg.solve(a.T@a+1000*np.eye(stage+1),a.T@target);r=target-a@co
        self.coef=np.linalg.solve(a.T@a+3000*np.eye(3),a.T@target)
        return self
    def design(self,x):
        z=self.coordinates(x);low=self.nuisance(x)
        return np.column_stack([((z@u)**3-low@projection)/scale for u,projection,scale in self.components])

_context=None
def fit(config):
    global _context
    training_only()
    if _context is None:
        base=load_base();_context=base,np.log(Y[:,1]/base.predict(X)[:,1])
    base,target=_context
    model=NuisanceCubic(layout='native_response_time_iron',**config).fit(X,target,base.base.time,base.base.iron)
    errors=np.array([d['training_direction_objective'] for d in model.diagnostics])-[-.00687112949424888,-.0056010756433956315,-.005601248242939457]
    return dict(configuration=config,diagnostics=model.diagnostics,log_errors=errors.tolist(),max_log_error=float(abs(errors).max())),model

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--configs',type=Path);p.add_argument('--output',required=True,type=Path);args=p.parse_args()
    out=args.output;out.mkdir()
    configs=json.loads(args.configs.read_text('utf-8')) if args.configs else [dict(lower_mode=m,drop_duplicate=d) for m in ['white','prewhite','white_standardized','unclipped'] for d in [False,True]]+[dict(lower_mode='white',lower_intercept=False)]
    from check_nuisance_coordinates import fit
    started=time.time();saved=[]
    for index,(record,model) in enumerate(Parallel(n_jobs=3)(delayed(fit)(c) for c in configs)):
        directory=out/f'candidate_{index:02d}';directory.mkdir();joblib.dump(model,directory/'cubic.joblib',compress=3)
        (directory/'training.json').write_text(json.dumps(record,indent=2),'utf-8');saved.append(dict(record,directory=str(directory)))
    (out/'completed.json').write_text(json.dumps(dict(seconds=time.time()-started,retained=saved,reference_csv_read=False,recovered_directions_used=False),indent=2),'utf-8')
    print(json.dumps([dict(configuration=r['configuration'],errors=r['log_errors']) for r in saved],indent=2))
