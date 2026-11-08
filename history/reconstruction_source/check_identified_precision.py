"""Check the remaining precision conventions, with independently fitted directions."""
import runtime
from runtime import X,Y,XT,load_base
from rng_state_recovery import training_only
from replay_rng_state import RNGOffsetCubic
from pathlib import Path
from joblib import Parallel,delayed
import numpy as np,json,joblib,time

class PrecisionCubic(RNGOffsetCubic):
    def __init__(self,start_precision='double',target_precision='double',**kwargs):
        super().__init__(normalize_starts=False,**kwargs)
        self.start_precision=start_precision;self.target_precision=target_precision
    def draw_starts(self,rng,z,residual,stage,all_starts):
        a=super().draw_starts(rng,z,residual,stage,all_starts)
        if self.start_precision=='round32_before':a=a.astype(np.float32).astype(float)
        if self.start_precision=='normalize32':
            a=a.astype(np.float32);a/=np.linalg.norm(a,axis=1)[:,None];return a.astype(float)
        if self.start_precision=='norm32':return a/np.linalg.norm(a.astype(np.float32),axis=1)[:,None]
        a/=np.linalg.norm(a,axis=1)[:,None]
        if self.start_precision=='round32_after':a=a.astype(np.float32).astype(float)
        return a
    def fit(self,x,residual,time,iron,stages=3):
        if self.target_precision=='raw32':residual=np.asarray(residual,dtype=np.float32).astype(float)
        elif self.target_precision=='center32':residual=(residual-residual.mean()).astype(np.float32).astype(float)
        elif self.target_precision=='all32':residual=np.asarray(residual,dtype=np.float32)
        return super().fit(x,residual,time,iron,stages)

_context=None
def fit(config):
    global _context
    training_only()
    if _context is None:
        b=load_base();_context=b,np.log(Y[:,1]/b.predict(X)[:,1])
    b,r=_context
    model=PrecisionCubic(seed=170104,layout='native_response_time_iron',projection_alpha=.01,
        direction_alpha=1000.,maxiter=25,ftol=1e-8,gtol=1e-6,**config).fit(X,r,b.base.time,b.base.iron)
    errors=np.array([v['training_direction_objective'] for v in model.diagnostics])-[-.00687112949424888,-.0056010756433956315,-.005601248242939457]
    return dict(configuration=config,diagnostics=model.diagnostics,log_errors=errors.tolist(),max_log_error=float(abs(errors).max())),model

if __name__=='__main__':
    out=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/precision_conventions');out.mkdir()
    configs=[{}]+[dict(start_precision=p) for p in ['round32_before','normalize32','norm32','round32_after']]+[dict(target_precision=p) for p in ['raw32','center32','all32']]
    from check_identified_precision import fit
    saved=[];started=time.time()
    for j,(row,model) in enumerate(Parallel(n_jobs=3)(delayed(fit)(c) for c in configs)):
        d=out/f'candidate_{j:02d}';d.mkdir();joblib.dump(model,d/'cubic.joblib',compress=3)
        np.savez(d/'predictions.npz',q_train=model.predict(X),q_test=model.predict(XT))
        (d/'training.json').write_text(json.dumps(row,indent=2),'utf-8');saved.append(dict(row,directory=str(d)))
    (out/'completed.json').write_text(json.dumps(dict(seconds=time.time()-started,retained=saved,reference_csv_read=False),indent=2),'utf-8')
    print(json.dumps([dict(config=r['configuration'],errors=r['log_errors']) for r in saved],indent=2),flush=True)
