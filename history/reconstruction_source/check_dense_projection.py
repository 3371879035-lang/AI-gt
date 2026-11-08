"""Compare cached full projection matrices with the factored projection."""
import runtime
from runtime import X,Y,load_base
from rng_state_recovery import training_only
from whitened_cubic import WhitenedCubicPursuit
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
from copy import deepcopy
from pathlib import Path
from joblib import Parallel,delayed
import numpy as np,json,joblib,time

class DenseProjectionCubic(WhitenedCubicPursuit):
    def __init__(self,projection_mode='hat',**kwargs):
        super().__init__(**kwargs);self.projection_mode=projection_mode
    def fit(self,x,residual,time,iron):
        self.time,self.iron=deepcopy(time),deepcopy(iron)
        self.scaler=StandardScaler().fit(self.raw(x))
        z=np.clip(self.scaler.transform(self.raw(x)),-3,3)
        vals,vecs=np.linalg.eigh(z.T@z/len(z))
        self.rotation=(vecs/np.sqrt(.2+.8*np.maximum(vals,0)))@vecs.T
        z=z@self.rotation;low=np.c_[np.ones(len(z)),z]
        inv=np.linalg.solve(low.T@low+.01*np.eye(low.shape[1]),low.T)
        matrix=low@inv
        if self.projection_mode=='hat_float32':matrix=matrix.astype(np.float32)
        if self.projection_mode=='complement':matrix=np.eye(len(z))-matrix
        def project(a):return matrix@a if self.projection_mode=='complement' else a-matrix@a
        target=np.asarray(residual)-np.mean(residual);r=target.copy();rng=np.random.default_rng(170104)
        self.components=[];self.diagnostics=[];columns=[]
        for stage in range(3):
            energy=r@r
            def objective(v):
                norm=np.linalg.norm(v);u=v/norm;t=z@u
                g=project(t**3);num,den=r@g,g@g
                jac=project(3*t[:,None]**2*z)
                grad=-2*num/den/energy*(jac.T@r-num/den*(jac.T@g))
                return -num*num/(den*energy),(grad-u*(u@grad))/norm
            starts=rng.normal(size=(3,z.shape[1]));starts/=np.linalg.norm(starts,axis=1)[:,None]
            fits=[minimize(objective,v,jac=True,method='L-BFGS-B',options=dict(maxiter=25,ftol=1e-8,gtol=1e-6)) for v in starts]
            f=min(fits,key=lambda f:f.fun);u=f.x/np.linalg.norm(f.x)
            raw=(z@u)**3;projection=inv@raw;col=project(raw);scale=col.std();col/=scale
            self.components.append((u,projection,scale));columns.append(col)
            self.diagnostics.append(dict(stage=stage,training_direction_objective=float(f.fun),iterations=int(f.nit),success=bool(f.success)))
            a=np.column_stack(columns);co=np.linalg.solve(a.T@a+1000*np.eye(stage+1),a.T@target);r=target-a@co
        self.coef=np.linalg.solve(a.T@a+3000*np.eye(3),a.T@target)
        self.training_design_drift=float(abs(a-self.design(x)).max())
        return self

def fit(config):
    training_only();base=load_base();target=np.log(Y[:,1]/base.predict(X)[:,1])
    model=DenseProjectionCubic(layout='native_response_time_iron',**config).fit(X,target,base.base.time,base.base.iron)
    errors=np.array([d['training_direction_objective'] for d in model.diagnostics])-[-.00687112949424888,-.0056010756433956315,-.005601248242939457]
    return dict(configuration=config,diagnostics=model.diagnostics,log_errors=errors.tolist(),
                max_log_error=float(abs(errors).max()),training_design_drift=model.training_design_drift),model

if __name__=='__main__':
    out=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/dense_projection');out.mkdir()
    from check_dense_projection import fit
    configs=[dict(projection_mode=m) for m in ['hat','complement','hat_float32']]
    saved=[];started=time.time()
    for j,(record,model) in enumerate(Parallel(n_jobs=3)(delayed(fit)(c) for c in configs)):
        d=out/f'candidate_{j:02d}';d.mkdir();joblib.dump(model,d/'cubic.joblib',compress=3)
        (d/'training.json').write_text(json.dumps(record,indent=2),'utf-8');saved.append(dict(record,directory=str(d)))
    (out/'completed.json').write_text(json.dumps(dict(seconds=time.time()-started,retained=saved,
        reference_csv_read=False,recovered_directions_used=False),indent=2),'utf-8')
    print(json.dumps(saved,indent=2))
