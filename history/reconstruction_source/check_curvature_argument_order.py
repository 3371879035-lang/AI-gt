"""Refit equivalent central differences with explicit argument evaluation order."""
import runtime
from runtime import X,Y,CTX,load_base
from rng_state_recovery import training_only
from layout_curvature import LayoutCurvature
from rebuilt_modules import CORE
from pathlib import Path
from itertools import product
from joblib import Parallel,delayed
import numpy as np,json,joblib,time

class ArgumentOrderCurvature(LayoutCurvature):
    def __init__(self,argument_order='centered',**kwargs):
        super().__init__(**kwargs);self.argument_order=argument_order
    def raw(self,x):
        ref=self.reference;z=ref.coords(x);h=.002;derivatives=[]
        for j,kind in enumerate(ref.kinds):
            assert kind in ['tanh','sin']
            activation=np.tanh if kind=='tanh' else np.sin
            w=np.exp(ref.p[2*j+1]);center=ref.p[2*j]
            if self.argument_order=='centered':
                a=z[:,j]-center;qm=w*a;qp=w*(a+h);qn=w*(a-h)
            elif self.argument_order=='activation':
                qm=w*(z[:,j]-center);qp=qm+w*h;qn=qm-w*h
            elif self.argument_order=='factored':
                qm=w*z[:,j]-w*center;qp=qm+w*h;qn=qm-w*h
            else:raise ValueError(self.argument_order)
            upper,middle,lower=activation(qp),activation(qm),activation(qn)
            if self.amplitude_position=='early':
                upper=upper*ref.c[j+2];middle=middle*ref.c[j+2];lower=lower*ref.c[j+2]
            if self.numerator_order=='symmetric':num=upper+lower-2*middle
            elif self.numerator_order=='left_associative':num=upper-2*middle+lower
            else:num=(upper-middle)+(lower-middle)
            derivative=num/(h*h)
            if self.amplitude_position=='late':derivative*=ref.c[j+2]
            derivatives.append(derivative)
        derivative=np.column_stack(derivatives)
        core=np.clip(self.input_scale.transform(x[CORE]),-4,4)
        high=np.column_stack([derivative[:,j]*core[:,k]*core[:,l] for j in range(5) for k in range(12) for l in range(k,12)])
        low=np.c_[np.ones(len(x)),core,derivative,(derivative[:,:,None]*core[:,None,:]).reshape(len(x),-1)]
        return np.array(high,order='F'),low

_context=None
def fit(config):
    global _context
    training_only()
    if _context is None:
        b=load_base();_context=b,b.base.base.r12.base.base.predict(X)
    base,p8=_context
    curve=ArgumentOrderCurvature(**config).fit(X,Y,CTX,base.base.iron,p8,base.base.time)
    return dict(configuration=config),curve

if __name__=='__main__':
    out=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/curvature_argument_order');out.mkdir()
    configs=[dict(argument_order=a,numerator_order=n,amplitude_position=p) for a,n,p in
             product(['centered','activation','factored'],['left_associative','symmetric','separate'],['early','late'])]
    from check_curvature_argument_order import fit
    started=time.time();saved=[]
    for j,(record,model) in enumerate(Parallel(n_jobs=3)(delayed(fit)(c) for c in configs)):
        d=out/f'candidate_{j:02d}';d.mkdir();joblib.dump(model,d/'curvature.joblib',compress=3)
        (d/'training.json').write_text(json.dumps(record,indent=2),'utf-8');saved.append(dict(record,directory=str(d)))
    (out/'completed.json').write_text(json.dumps(dict(seconds=time.time()-started,retained=saved,
        reference_csv_read=False,recovered_directions_used=False),indent=2),'utf-8')
    print(json.dumps(dict(candidates=len(saved),seconds=time.time()-started)))
