"""Label-only curvature refits across per-response floating point kernels."""
import runtime
from runtime import X,Y,XT,TEST,load_base
from restored_curvature import RestoredCurvature
from rebuilt_modules import CORE
from sklearn.preprocessing import StandardScaler
from copy import deepcopy
from pathlib import Path
from itertools import product
import math,json,time,csv,joblib,numpy as np,mpmath as mp

OUT=Path('D:/AI钢铁/C17_rebuild/rescue_15m_iron')
def evaluate(q,kind,mode):
    if mode=='numpy':return np.tanh(q) if kind=='tanh' else np.sin(q)
    if mode=='math':
        fun=math.tanh if kind=='tanh' else math.sin
        return np.array([fun(float(v)) for v in q])
    if mode=='correct':
        fun=mp.tanh if kind=='tanh' else mp.sin
        with mp.workdps(60):return np.array([float(fun(float(v))) for v in q])
    raise ValueError(mode)

def derivatives(ref,x,modes,argument='centered',order='separate'):
    z=ref.coords(x);h=.002;cols=[]
    for j,kind in enumerate(ref.kinds):
        w=np.exp(ref.p[2*j+1]);c=ref.p[2*j]
        if argument=='native':qm=w*(z[:,j]-c);qp=w*((z[:,j]+h)-c);qn=w*((z[:,j]-h)-c)
        elif argument=='centered':
            a=z[:,j]-c;qm=w*a;qp=w*(a+h);qn=w*(a-h)
        else:raise ValueError(argument)
        up=evaluate(qp,kind,modes[j])*ref.c[j+2]
        mid=evaluate(qm,kind,modes[j])*ref.c[j+2]
        down=evaluate(qn,kind,modes[j])*ref.c[j+2]
        local_order=order[j] if isinstance(order,(tuple,list)) else order
        if local_order=='left':num=up-2*mid+down
        elif local_order=='symmetric':num=up+down-2*mid
        else:num=(up-mid)+(down-mid)
        cols.append(num/(h*h))
    return np.column_stack(cols)

def matrices(core,d):
    high=np.column_stack([d[:,j]*core[:,k]*core[:,l] for j in range(5) for k in range(12) for l in range(k,12)])
    low=np.c_[np.ones(len(core)),core,d,(d[:,:,None]*core[:,None,:]).reshape(len(core),-1)]
    return np.asfortranarray(high),low

class MixedKernelCurvature(RestoredCurvature):
    def __init__(self,modes,argument='centered',order='separate'):
        self.modes=tuple(modes);self.argument=argument;self.order=order
    def raw(self,x):
        d=derivatives(self.reference,x,self.modes,self.argument,self.order)
        core=np.clip(self.input_scale.transform(x[CORE]),-4,4)
        return matrices(core,d)

def main():
    OUT.mkdir(exist_ok=True);start=time.perf_counter()
    base=load_base();ref=base.base.iron
    model=joblib.load(Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/argument_centered_refit/model.joblib'))
    p16=base.predict(XT);g=model.group.predict(XT)-model.time.predict(XT)
    p8=base.base.base.r12.base.base.predict(X);r=np.log(Y[:,0]/p8[:,0]);r-=r.mean()
    input_scale=StandardScaler().fit(X[CORE]);core=np.clip(input_scale.transform(X[CORE]),-4,4)
    core_test=np.clip(input_scale.transform(XT[CORE]),-4,4)
    modes=['numpy','math','correct']
    # All quantities below are functions of input features and original labels.
    prepared={}
    for mode in modes:
        prepared[mode]=(derivatives(ref,X,[mode]*5),derivatives(ref,XT,[mode]*5))
    saved=[];preds=[]
    from rescue_iron_mixed import MixedKernelCurvature
    for index,choice in enumerate(product(modes,repeat=5)):
        dt=np.column_stack([prepared[k][0][:,j] for j,k in enumerate(choice)])
        dv=np.column_stack([prepared[k][1][:,j] for j,k in enumerate(choice)])
        high,low=matrices(core,dt);high_v,low_v=matrices(core_test,dv)
        scale=StandardScaler().fit(high)
        high=np.clip(scale.transform(high),-6,6);high_v=np.clip(scale.transform(high_v),-6,6)
        projection=np.linalg.solve(low.T@low+.1*np.eye(low.shape[1]),low.T@high)
        a=high-low@projection;av=high_v-low_v@projection
        mean=a.mean(0);sd=np.maximum(a.std(0),1e-6)
        a=np.clip((a-mean)/sd,-8,8);av=np.clip((av-mean)/sd,-8,8)
        coef=np.linalg.solve(a.T@a+100000*np.eye(a.shape[1]),a.T@r)
        pred=p16[:,0]*np.exp(.57*g-3*(av@coef))
        curve=MixedKernelCurvature(choice);curve.reference=deepcopy(ref);curve.input_scale=input_scale
        curve.high_scale=scale;curve.projection=projection;curve.mean=mean;curve.scale=sd;curve.coef=coef
        d=OUT/f'candidate_{index:03d}';d.mkdir()
        joblib.dump(curve,d/'curvature.joblib',compress=3)
        saved.append(dict(index=index,modes=choice,directory=str(d)));preds.append(pred)
    np.savez(OUT/'predictions.npz',predictions=np.array(preds))
    (OUT/'training.json').write_text(json.dumps(dict(candidates=saved,seconds=time.perf_counter()-start,
        original_csv_read_during_fit=False,recovered_direction_vectors_used=False),indent=2),'utf-8')
    # Selection starts only after all models have finished fitting.
    with (runtime.ROOT/'reference_c17.csv').open(encoding='utf-8-sig',newline='') as f:gold=list(csv.reader(f))[1:]
    truth=np.array([float(row[1]) for row in gold]);rows=[]
    for record,p in zip(saved,preds):
        e=p-truth;equal=sum(f'{v:.10f}'==row[1] for v,row in zip(p,gold))
        rows.append(dict(record,mean=float(abs(e).mean()),maximum=float(abs(e).max()),exact=equal,rms=float(np.sqrt(np.mean(e*e)))))
    rows.sort(key=lambda r:(-r['exact'],r['mean']))
    (OUT/'comparison.json').write_text(json.dumps(rows,indent=2),'utf-8')
    print(json.dumps(dict(seconds=time.perf_counter()-start,best_by_exact=rows[:6],best_by_mean=sorted(rows,key=lambda r:r['mean'])[:3]),indent=2),flush=True)

if __name__=='__main__':main()
