"""Check whether cached or single-precision response geometry explains the gap."""
import runtime
from runtime import X,Y,load_base
from trace_cubic import TraceCubicPursuit
from rng_state_recovery import training_only
from sklearn.preprocessing import StandardScaler
from copy import deepcopy
from pathlib import Path
from joblib import Parallel,delayed
import numpy as np,json,joblib,time

class GeometryPrecisionCubic(TraceCubicPursuit):
    def __init__(self,precision='double',**kwargs):super().__init__(**kwargs);self.precision=precision
    def coordinates(self,x):
        z=np.clip(self.scaler.transform(self.raw(x)),-3,3)
        if self.precision=='unrotated32':z=z.astype(np.float32).astype(float)
        z=z@self.rotation
        return z.astype(np.float32).astype(float) if self.precision=='rotated32' else z
    def fit(self,x,residual,time,iron,stages=3):
        self.time,self.iron=deepcopy(time),deepcopy(iron);self.scaler=StandardScaler().fit(self.raw(x))
        z=np.clip(self.scaler.transform(self.raw(x)),-3,3)
        if self.precision=='unrotated32':z=z.astype(np.float32).astype(float)
        cov=z.T@z/len(z)
        if self.precision=='covariance32':cov=cov.astype(np.float32).astype(float)
        if self.precision=='eigensolver32':cov=cov.astype(np.float32)
        values,vectors=np.linalg.eigh(cov)
        self.rotation=(vectors/np.sqrt(.2+.8*np.maximum(values,0)))@vectors.T
        if self.precision=='rotation32':self.rotation=self.rotation.astype(np.float32).astype(float)
        return super().fit(x,residual,time,iron,stages)

_context=None
def fit(config):
    global _context
    training_only()
    if _context is None:
        b=load_base();_context=b,np.log(Y[:,1]/b.predict(X)[:,1])
    b,r=_context
    m=GeometryPrecisionCubic(seed=170104,layout='native_response_time_iron',normalize_starts=True,
        projection_alpha=.01,direction_alpha=1000.,maxiter=25,ftol=1e-8,gtol=1e-6,**config).fit(X,r,b.base.time,b.base.iron)
    e=np.array([v['training_direction_objective'] for v in m.diagnostics])-[-.00687112949424888,-.0056010756433956315,-.005601248242939457]
    return dict(configuration=config,diagnostics=m.diagnostics,log_errors=e.tolist(),max_log_error=float(abs(e).max())),m

if __name__=='__main__':
    out=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/geometry_precision');out.mkdir()
    configs=[dict(precision=p) for p in ['covariance32','eigensolver32','unrotated32','rotated32','rotation32']]
    from check_whitening_precision import fit
    saved=[];started=time.time()
    for j,(row,m) in enumerate(Parallel(n_jobs=3)(delayed(fit)(c) for c in configs)):
        d=out/f'candidate_{j:02d}';d.mkdir();joblib.dump(m,d/'cubic.joblib',compress=3)
        (d/'training.json').write_text(json.dumps(row,indent=2),'utf-8');saved.append(dict(row,directory=str(d)))
    (out/'completed.json').write_text(json.dumps(dict(seconds=time.time()-started,retained=saved,reference_csv_read=False),indent=2),'utf-8')
    print(json.dumps([dict(config=r['configuration'],errors=r['log_errors']) for r in saved],indent=2),flush=True)
