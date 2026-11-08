"""Fit explicit objective normalizations using original labels only."""
import runtime
from runtime import X,Y,load_base
from rng_state_recovery import training_only
from whitened_cubic import WhitenedCubicPursuit
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
from copy import deepcopy
from pathlib import Path
from joblib import Parallel,delayed
import numpy as np,json,joblib,time,argparse

class NormalizedScoreCubic(WhitenedCubicPursuit):
    def __init__(self,score_mode='raw',epsilon=0.,model_scale_float32=False,**kwargs):
        super().__init__(**kwargs)
        self.score_mode=score_mode;self.epsilon=epsilon;self.model_scale_float32=model_scale_float32
    def fit(self,x,residual,time,iron):
        self.time,self.iron=deepcopy(time),deepcopy(iron)
        self.scaler=StandardScaler().fit(self.raw(x))
        z=np.clip(self.scaler.transform(self.raw(x)),-3,3)
        vals,vecs=np.linalg.eigh(z.T@z/len(z))
        self.rotation=(vecs/np.sqrt(.2+.8*np.maximum(vals,0)))@vecs.T
        z=z@self.rotation;low=np.c_[np.ones(len(z)),z];n=len(z)
        inv=np.linalg.solve(low.T@low+.01*np.eye(low.shape[1]),low.T)
        target=np.asarray(residual)-np.mean(residual);r=target.copy();rng=np.random.default_rng(170104)
        self.components=[];self.diagnostics=[];columns=[]
        for stage in range(3):
            energy=r@r
            def objective(v):
                norm=np.linalg.norm(v);u=v if self.parameterization=='raw' else v/norm;t=z@u
                raw=t**3;g=raw-low@(inv@raw)
                jac=3*t[:,None]**2*z;jac-=low@(inv@jac)
                num=r@g;den=g@g;d_den=2*jac.T@g
                target_energy=energy;add_product=0.
                if self.score_mode=='std_float32':
                    sd=g.std();cast_sd=float(np.float32(sd));den=n*cast_sd**2
                    d_den=2*cast_sd/sd*(jac.T@(g-g.mean()))
                elif self.score_mode=='centered':
                    gc=g-g.mean();den=gc@gc;d_den=2*jac.T@gc
                elif self.score_mode=='mean_atom_epsilon':den+=n*self.epsilon
                elif self.score_mode=='mean_target_epsilon':target_energy+=n*self.epsilon
                elif self.score_mode=='mean_product_epsilon':add_product=n*n*self.epsilon
                elif self.score_mode=='dot_atom_epsilon':den+=self.epsilon
                elif self.score_mode=='dot_target_epsilon':target_energy+=self.epsilon
                elif self.score_mode=='dot_product_epsilon':add_product=self.epsilon
                denominator=den*target_energy+add_product
                grad=-2*num/denominator*(jac.T@r)+num*num/(denominator**2)*target_energy*d_den
                return -num*num/denominator,grad if self.parameterization=='raw' else (grad-u*(u@grad))/norm
            starts=rng.normal(size=(3,z.shape[1]));starts/=np.linalg.norm(starts,axis=1)[:,None]
            fits=[minimize(objective,v,jac=True,method='L-BFGS-B',options=dict(maxiter=25,ftol=1e-8,gtol=1e-6)) for v in starts]
            f=min(fits,key=lambda f:f.fun);u=f.x/np.linalg.norm(f.x)
            raw=(z@u)**3;projection=inv@raw;col=raw-low@projection;scale=col.std()
            if self.model_scale_float32:scale=float(np.float32(scale))
            col/=scale;columns.append(col);self.components.append((u,projection,scale))
            self.diagnostics.append(dict(stage=stage,training_direction_objective=float(f.fun),iterations=int(f.nit),success=bool(f.success)))
            a=np.column_stack(columns);co=np.linalg.solve(a.T@a+1000*np.eye(stage+1),a.T@target);r=target-a@co
        self.coef=np.linalg.solve(a.T@a+3000*np.eye(3),a.T@target)
        return self

_context=None
def fit(config):
    global _context
    training_only()
    if _context is None:
        base=load_base();_context=base,np.log(Y[:,1]/base.predict(X)[:,1])
    base,target=_context
    model=NormalizedScoreCubic(layout='native_response_time_iron',**config).fit(X,target,base.base.time,base.base.iron)
    errors=np.array([d['training_direction_objective'] for d in model.diagnostics])-[-.00687112949424888,-.0056010756433956315,-.005601248242939457]
    return dict(configuration=config,diagnostics=model.diagnostics,log_errors=errors.tolist(),max_log_error=float(abs(errors).max())),model

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--configs',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    out=args.output or Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/normalized_objective_fits');out.mkdir()
    configs=[{},dict(score_mode='centered'),dict(score_mode='std_float32'),
             dict(score_mode='std_float32',model_scale_float32=True)]
    configs += [dict(score_mode=mode,epsilon=e) for mode,es in [
        ('mean_product_epsilon',[1e-12,1e-10]),('mean_atom_epsilon',[1e-12,1e-8]),('mean_target_epsilon',[1e-12,1e-10])] for e in es]
    if args.configs:configs=json.loads(args.configs.read_text('utf-8'))
    from check_objective_normalization import fit
    started=time.time();saved=[]
    for index,(record,model) in enumerate(Parallel(n_jobs=3)(delayed(fit)(c) for c in configs)):
        directory=out/f'candidate_{index:02d}';directory.mkdir();joblib.dump(model,directory/'cubic.joblib',compress=3)
        (directory/'training.json').write_text(json.dumps(record,indent=2),'utf-8');saved.append(dict(record,directory=str(directory)))
    (out/'completed.json').write_text(json.dumps(dict(seconds=time.time()-started,retained=saved,
        reference_csv_read=False,recovered_directions_used=False),indent=2),'utf-8')
    print(json.dumps([dict(configuration=r['configuration'],errors=r['log_errors'],iterations=[d['iterations'] for d in r['diagnostics']]) for r in saved],indent=2))
