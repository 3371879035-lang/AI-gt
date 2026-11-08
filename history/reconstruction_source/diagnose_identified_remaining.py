"""Offline diagnosis of the remaining gap; recovered directions never enter training."""
import runtime
from runtime import X,Y,XT
from pathlib import Path
import numpy as np
import pandas as pd
import joblib,json

if __name__=='__main__':
    root=Path('D:/AI钢铁/C17_rebuild')
    out=root/'identified_seed170104_20261102/remaining_diagnosis';out.mkdir()
    trained=joblib.load(root/'identified_seed170104_20261102/full_model/model.joblib')
    diagnostic=joblib.load(root/'csv_direction_recovery_20261102/model.joblib')
    expected=pd.read_csv(Path(__file__).parent/'reference_c17.csv').iloc[:,1:].to_numpy()
    g,h,q=trained.components(XT);gd,hd,qd=diagnostic.components(XT)
    def stats(d):return dict(mean_absolute=float(abs(d).mean()),maximum_absolute=float(abs(d).max()))
    parts={name:stats(a-b) for name,a,b in [('group_log',g,gd),('curvature_log',h,hd),('cubic_log',q,qd)]}
    p=trained.predict(XT);pdg=diagnostic.predict(XT)
    parts['full_time_error_seconds']=stats((p[:,1]-expected[:,1])*60)
    parts['diagnostic_time_error_seconds']=stats((pdg[:,1]-expected[:,1])*60)
    parts['group_contribution_seconds']=stats((np.exp(1.5*(g-gd))-1)*pdg[:,1]*60)
    parts['cubic_contribution_seconds']=stats((np.exp(-.5*(q-qd))-1)*pdg[:,1]*60)

    z=trained.cubic.coordinates(X);zd=diagnostic.cubic.coordinates(X)
    lower=np.c_[np.ones(len(z)),z]
    inverse=np.linalg.solve(lower.T@lower+.01*np.eye(lower.shape[1]),lower.T)
    target=np.log(Y[:,1]/trained.base.predict(X)[:,1]);target-=target.mean();r=target.copy()
    left,singular,right=np.linalg.svd(z,full_matrices=False);keep=singular>singular[0]*1e-12
    zinv=(right[keep].T/singular[keep])@left[:,keep].T
    null=right[~keep].T
    recorded=[-.00687112949424888,-.0056010756433956315,-.005601248242939457]
    rows=[];cols=[]
    for stage in range(3):
        actual_u=trained.cubic.components[stage][0];t=z@actual_u
        recovered_t=zd@diagnostic.cubic.components[stage][0]
        if t@recovered_t<0:recovered_t=-recovered_t
        direction_distance=np.linalg.norm(t/np.linalg.norm(t)-recovered_t/np.linalg.norm(recovered_t))
        # Align the diagnostic physical direction to the trained direction's
        # norm and null component, only to inspect the same objective scale.
        effective=zinv@recovered_t
        nullpart=null@(null.T@actual_u)
        effective*=np.sqrt(1-nullpart@nullpart)/np.linalg.norm(effective)
        u=effective+nullpart
        raw=(z@u)**3;projection=inverse@raw;column=raw-lower@projection
        n,d,e=r@column,column@column,r@r
        loss=-n*n/(d*e)
        rows.append(dict(stage=stage,physical_direction_distance=float(direction_distance),
            reference_function_loss=float(loss),original_recorded_loss=recorded[stage],
            reference_loss_error=float(loss-recorded[stage]),column_energy=float(d),residual_energy=float(e),
            implied_denominator_epsilon=float(-n*n/(recorded[stage]*e)-d),
            implied_residual_energy_epsilon=float(-n*n/(recorded[stage]*d)-e),
            null_component_norm=float(np.linalg.norm(nullpart))))
        cols.append(column/column.std());a=np.column_stack(cols)
        r=target-a@np.linalg.solve(a.T@a+1000*np.eye(stage+1),a.T@target)
    report=dict(scope='Offline method diagnosis only. No fitted model or recovered direction is exported.',
                component_differences=parts,directions=rows)
    (out/'diagnostic.json').write_text(json.dumps(report,indent=2),'utf-8')
    print(json.dumps(report,indent=2),flush=True)
