"""Per-response arithmetic-order identification, original-label fits only."""
import runtime
from runtime import X,Y,XT,load_base
from rescue_iron_mixed import MixedKernelCurvature,derivatives,matrices,OUT
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from itertools import product
from copy import deepcopy
import numpy as np,json,joblib,csv,time

def main():
    out=OUT/'per_response_orders';out.mkdir();start=time.perf_counter()
    base=load_base();ref=base.base.iron
    model=joblib.load(Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102/argument_centered_refit/model.joblib'))
    p16=base.predict(XT);g=model.group.predict(XT)-model.time.predict(XT)
    p8=base.base.base.r12.base.base.predict(X);r=np.log(Y[:,0]/p8[:,0]);r-=r.mean()
    inp=StandardScaler().fit(X[model.curvature.input_scale.feature_names_in_])
    core=np.clip(inp.transform(X[model.curvature.input_scale.feature_names_in_]),-4,4)
    cv=np.clip(inp.transform(XT[model.curvature.input_scale.feature_names_in_]),-4,4)
    choices=[['numpy','correct','correct','math','numpy'],['numpy','correct','numpy','math','numpy']]
    saved=[];preds=[]
    for family,modes in enumerate(choices):
        prepared={order:(derivatives(ref,X,modes,order=order),derivatives(ref,XT,modes,order=order)) for order in ['left','symmetric','separate']}
        for order in product(['left','symmetric','separate'],repeat=5):
            dt=np.column_stack([prepared[v][0][:,j] for j,v in enumerate(order)])
            dv=np.column_stack([prepared[v][1][:,j] for j,v in enumerate(order)])
            a,l=matrices(core,dt);av,lv=matrices(cv,dv)
            sc=StandardScaler().fit(a);a=np.clip(sc.transform(a),-6,6);av=np.clip(sc.transform(av),-6,6)
            proj=np.linalg.solve(l.T@l+.1*np.eye(l.shape[1]),l.T@a)
            a-=l@proj;av-=lv@proj;mean=a.mean(0);sd=np.maximum(a.std(0),1e-6)
            a=np.clip((a-mean)/sd,-8,8);av=np.clip((av-mean)/sd,-8,8)
            coef=np.linalg.solve(a.T@a+100000*np.eye(a.shape[1]),a.T@r)
            pred=p16[:,0]*np.exp(.57*g-3*(av@coef))
            curve=MixedKernelCurvature(modes,order=order);curve.reference=deepcopy(ref);curve.input_scale=inp
            curve.high_scale=sc;curve.projection=proj;curve.mean=mean;curve.scale=sd;curve.coef=coef
            d=out/f'candidate_{len(saved):03d}';d.mkdir();joblib.dump(curve,d/'curvature.joblib',compress=3)
            saved.append(dict(family=family,modes=modes,order=order,directory=str(d)));preds.append(pred)
    np.savez(out/'predictions.npz',predictions=np.array(preds))
    (out/'training.json').write_text(json.dumps(dict(candidates=saved,seconds=time.perf_counter()-start,original_csv_read_during_fit=False,recovered_directions_used=False),indent=2),'utf-8')
    with (runtime.ROOT/'reference_c17.csv').open(encoding='utf-8-sig',newline='') as f:gold=list(csv.reader(f))[1:]
    truth=np.array([float(row[1]) for row in gold]);rows=[]
    for record,p in zip(saved,preds):
        err=p-truth;rows.append(dict(record,mean=float(abs(err).mean()),maximum=float(abs(err).max()),exact=sum(f'{a:.10f}'==b[1] for a,b in zip(p,gold))))
    rows.sort(key=lambda r:(-r['exact'],r['mean']));(out/'comparison.json').write_text(json.dumps(rows,indent=2),'utf-8')
    print(json.dumps(dict(seconds=time.perf_counter()-start,best=rows[:5],best_mean=sorted(rows,key=lambda r:r['mean'])[:3]),indent=2),flush=True)

if __name__=='__main__':main()
