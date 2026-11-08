"""Offline formula fingerprints at trained and CSV-diagnosed directions.

No direction vectors, fitted weights, or new predictive model are exported.
"""
import runtime
from runtime import X,Y
from pathlib import Path
import numpy as np,joblib,json

root=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102')
out=root/'objective_normalization';out.mkdir()
trained=joblib.load(root/'full_model/model.joblib')
diagnostic=joblib.load(root.parent/'csv_direction_recovery_20261102/model.joblib')
z=trained.cubic.coordinates(X);zd=diagnostic.cubic.coordinates(X)
b=np.c_[np.ones(len(z)),z]
inv=np.linalg.solve(b.T@b+.01*np.eye(b.shape[1]),b.T)
target=np.log(Y[:,1]/trained.base.predict(X)[:,1]);target-=target.mean()
left,singular,right=np.linalg.svd(z,full_matrices=False)
keep=singular>singular[0]*1e-12
zinv=(right[keep].T/singular[keep])@left[:,keep].T
null=right[~keep].T
recorded=np.array([-.00687112949424888,-.0056010756433956315,-.005601248242939457])
sources={};statistics={}
for source in ['trained','diagnosed']:
    r=target.copy();columns=[];scores={};stats=[]
    for stage in range(3):
        u=trained.cubic.components[stage][0]
        if source=='diagnosed':
            t=zd@diagnostic.cubic.components[stage][0]
            if (z@u)@t<0:t=-t
            physical=zinv@t;nullpart=null@(null.T@u)
            physical*=np.sqrt(1-nullpart@nullpart)/np.linalg.norm(physical)
            u=physical+nullpart
        raw=(z@u)**3;g=raw-b@(inv@raw)
        num,den,energy=r@g,g@g,r@r;n=len(g)
        sd=g.std();rms=np.sqrt(np.mean(g*g))
        values=dict(raw_dot=-num*num/(den*energy),
                    corrcoef=-np.corrcoef(r,g)[0,1]**2,
                    mean_product=-(np.mean(g*r)**2)/(np.mean(g*g)*np.mean(r*r)),
                    gain=-((r-(num/den)*g)@(r-(num/den)*g)-energy)/(-energy))
        for name,scale in [('std',sd),('rms',rms),('std_float32',float(np.float32(sd))),
                           ('rms_float32',float(np.float32(rms)))]+[(f'std_round_{d}',np.round(sd,d)) for d in [6,8,10,12]]:
            col=g/scale
            values[name+'_assuming_unit_variance']=-(r@col)**2/(n*energy)
        for epsilon in [1e-12,1e-10,1e-8,1e-6]:
            values[f'std_plus_{epsilon}']=-(r@(g/(sd+epsilon)))**2/(n*energy)
            values[f'mean_product_eps_{epsilon}']=-np.mean(g*r)**2/(np.mean(g*g)*np.mean(r*r)+epsilon)
            values[f'mean_atom_eps_{epsilon}']=-np.mean(g*r)**2/((np.mean(g*g)+epsilon)*np.mean(r*r))
            values[f'mean_target_eps_{epsilon}']=-np.mean(g*r)**2/(np.mean(g*g)*(np.mean(r*r)+epsilon))
            values[f'dot_product_eps_{epsilon}']=-num*num/(den*energy+epsilon)
        col32=(g/sd).astype(np.float32)
        values['normalized_atom_float32_assume_unit_variance']=-(r@col32)**2/(n*energy)
        for name,value in values.items():scores.setdefault(name,[]).append(float(value))
        stats.append(dict(stage=stage,column_mean=float(g.mean()),column_std=float(sd),
                          column_energy=float(den),residual_energy=float(energy)))
        columns.append(g/sd);a=np.column_stack(columns)
        r=target-a@np.linalg.solve(a.T@a+1000*np.eye(stage+1),a.T@target)
    sources[source]=sorted([dict(formula=name,values=v,errors=(np.array(v)-recorded).tolist(),
        maximum_error=float(np.max(abs(np.array(v)-recorded)))) for name,v in scores.items()],
        key=lambda row:row['maximum_error'])
    statistics[source]=stats
report=dict(scope='Offline diagnosis only; no new model or recovered direction is exported.',
            original=recorded.tolist(),statistics=statistics,formula_fingerprints=sources)
(out/'fingerprints.json').write_text(json.dumps(report,indent=2),'utf-8')
for name,rows in sources.items():
    print(name)
    print(json.dumps(rows[:8],indent=2))
    print('first-stage closest',json.dumps(sorted(rows,key=lambda r:abs(r['errors'][0]))[:5],indent=2))
