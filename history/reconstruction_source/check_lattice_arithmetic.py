"""Check posterior-cost arithmetic while preserving the recovered lattice model."""
import runtime
from runtime import X,Y,XT,CTX,load_base
from rebuilt_modules import GroupedLattice,TIME
from rng_state_recovery import training_only
from pathlib import Path
from itertools import product
from scipy.special import logsumexp
from joblib import Parallel,delayed
import numpy as np,json,joblib,time

class ArithmeticLattice(GroupedLattice):
    def __init__(self,cost_mode='einsum',noise_mode='lstsq',**kwargs):
        super().__init__(**kwargs);self.cost_mode=cost_mode;self.noise_mode=noise_mode
    def fit(self,x,y,context,reference):
        raw=context[TIME].to_numpy();self.scale=raw.std(0);n=len(reference.features)
        centers=np.r_[reference.p[:2*n:2],reference.p[2*n+1:2*n+3]]
        self.location=.5*(np.median(raw,0)+reference.mean+reference.std*centers)
        native=np.exp(reference.p[1:2*n:2])*self.scale[:n]/reference.std[:n]
        self.width=float(np.round(np.median(native[[0,1,3]])/.2)*.2)
        self.pair=float(np.round(np.exp(reference.p[2*n])*np.prod(self.scale[-2:]/reference.std[-2:])/.2)*.2)
        target=np.log(y[:,1]);mean=target.mean();r=target-mean
        center=self.design(x,self.width,self.pair);center-=center.mean(0)
        if self.noise_mode=='solve':coef=np.linalg.solve(center.T@center,center.T@r)
        else:coef=np.linalg.lstsq(center,r,rcond=None)[0]
        residual=r-center@coef;noise=float(residual@residual/(len(x)-6))
        neighbor=.005*np.array(list(product([-1,0,1],repeat=5)));states=[];costs=[]
        for width,pair in product(self.width+self.width_step*np.array([-1,0,1]),self.pair+self.pair_step*np.array([-1,0,1])):
            a=self.design(x,width,pair);am=a.mean(0);a-=am;gram=a.T@a;rhs=a.T@r
            continuous=np.linalg.solve(gram,rhs);co=np.round(continuous/.005)*.005+neighbor
            if self.cost_mode=='einsum':sse=r@r-2*co@rhs+np.einsum('bi,ij,bj->b',co,gram,co)
            elif self.cost_mode=='matmul':sse=r@r-2*co@rhs+np.sum((co@gram)*co,axis=1)
            elif self.cost_mode=='direct':
                diff=r[:,None]-a@co.T;sse=np.sum(diff*diff,axis=0)
            elif self.cost_mode=='around_ols':
                res=r-a@continuous;diff=co-continuous;sse=res@res+np.einsum('bi,ij,bj->b',diff,gram,diff)
            elif self.cost_mode=='uncentered':
                intercept=mean-am@co.T;diff=target[:,None]-(self.design(x,width,pair)@co.T+intercept);sse=np.sum(diff*diff,axis=0)
            costs.append(sse);states.append((width,pair,am,co))
        costs=np.array(costs);lw=-(costs-costs.min())/(4*noise);weights=np.exp(lw-logsumexp(lw))
        self.components=[]
        for k,(width,pair,am,co) in enumerate(states):
            mass=weights[k].sum();coef=weights[k]@co
            self.components.append((width,pair,mass*mean-am@coef,coef))
        self.diagnostics=dict(noise=noise,minimum_sse=float(costs.min()),
            noise_difference=noise-.0019792470564203835,sse_difference=float(costs.min()-5.447095891914913))
        return self

_base=None
def fit(config):
    global _base
    training_only()
    if _base is None:_base=load_base()
    model=ArithmeticLattice(**config).fit(X,Y,CTX,_base.base.time)
    return dict(configuration=config,diagnostics=model.diagnostics),model

if __name__=='__main__':
    out=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/lattice_arithmetic');out.mkdir()
    configs=[dict(cost_mode=c,noise_mode=n) for c,n in product(['einsum','matmul','direct','around_ols','uncentered'],['lstsq','solve'])]
    from check_lattice_arithmetic import fit
    saved=[];started=time.time()
    for j,(row,model) in enumerate(Parallel(n_jobs=3)(delayed(fit)(c) for c in configs)):
        d=out/f'candidate_{j:02d}';d.mkdir();joblib.dump(model,d/'lattice.joblib',compress=3)
        (d/'training.json').write_text(json.dumps(row,indent=2),'utf-8');saved.append(dict(row,directory=str(d)))
    (out/'completed.json').write_text(json.dumps(dict(seconds=time.time()-started,retained=saved,reference_csv_read=False),indent=2),'utf-8')
    print(json.dumps(saved,indent=2),flush=True)
