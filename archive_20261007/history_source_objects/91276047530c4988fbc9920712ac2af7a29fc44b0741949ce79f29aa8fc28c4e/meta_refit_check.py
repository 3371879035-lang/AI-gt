"""Fresh simplex LAD head audit, fixed saved base-model pool, no base retraining."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import json, warnings, numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack, eye
R=Path('D:/AI+钢铁1'); O=Path(__file__).resolve().parent
with np.load(R/'research/stack3_A.npz',allow_pickle=False) as z:
    A=z['A']; y=z['yb']; t2=z['T2']; names=list(map(str,z['names']))
with np.load(R/'research/stack2_weights.npz',allow_pickle=False) as z:
    ix=[names.index(str(n)) for n in z['names']]
fs=[]
for f in ('dev0','dev1'):
    fs.append(np.asarray(json.loads((R/'repro_repo/work/agent_dream_20260927_v4/evidence/r19b'/f/'PROTOCOL.json').read_text(encoding='utf-8'))['fold']['valid'],int))
fs.append(np.asarray(json.loads((R/'repro_repo/work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json').read_text(encoding='utf-8'))['fold']['valid'],int))
sub=np.unique(np.concatenate(fs)); D=A[:,ix]-t2[:,None]; r=y-t2; p=D.shape[1]; rows=[]
for i,inds in enumerate(fs):
    va=np.isin(sub,inds);tr=~va;n=int(tr.sum());B=csr_matrix(D[tr]);I=eye(n,format='csr')
    G=vstack([hstack([B,-I]),hstack([-B,-I])],format='csr'); b=np.r_[r[tr],-r[tr]]
    c=np.r_[np.zeros(p),np.ones(n)/n]
    E=csr_matrix(np.r_[np.ones(p),np.zeros(n)].reshape(1,-1))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res=linprog(c,A_ub=G,b_ub=b,A_eq=E,b_eq=[1.],bounds=[(0,None)]*(p+n),method='highs',options={'time_limit':15.,'threads':1})
    row={'heldout_base_fold':i,'success':bool(res.success),'status':int(res.status),'message':res.message}
    if res.success:
        w=res.x[:p];shift=float((D[tr]@w).mean());out={}
        for lam in (1.,1.25):
            q=t2[va]+lam*(D[va]@w-shift)
            out[str(lam)]=float((np.abs(y[va]-q)-np.abs(y[va]-t2[va])).mean())
        row.update(dMAE=out,sum_w=float(w.sum()),active=int((w>1e-6).sum()),train_obj=res.fun,train_objective_error=abs(res.fun-float(np.abs(r[tr]-D[tr]@w).mean())))
    rows.append(row)
report={'scope':'Fresh weight fitting only, fixed stack2 pool; this is not end-to-end nested CV and not official validation. No full-fit initial weights used.', 'rows':rows}
if all(row['success'] for row in rows):
    report['mean_dMAE']={str(lam):float(np.mean([row['dMAE'][str(lam)] for row in rows])) for lam in (1.,1.25)}
(O/'FRESH_META_REFIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False))
