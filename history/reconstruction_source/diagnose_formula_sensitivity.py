"""Use CSV differences after all fits to identify which formula needs attention."""
import runtime
from runtime import XT
from pathlib import Path
import numpy as np,pandas as pd,json,joblib

if __name__=='__main__':
    root=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102')
    out=root/'remaining_diagnosis/formula_checks'
    rows=json.loads((out/'completed.json').read_text('utf-8'))['retained']
    arrays=[np.load(Path(r['directory'])/'predictions.npz')['q_test'] for r in rows]
    model=joblib.load(root/'full_model/model.joblib');g=model.components(XT)[0]
    reference=pd.read_csv(Path(__file__).parent/'reference_c17.csv').iloc[:,2].to_numpy()
    prefix=model.base.predict(XT)[:,1]*np.exp(1.5*g)
    qtarget=-2*np.log(reference/prefix);residual=qtarget-arrays[0]
    directions=np.column_stack([a-arrays[0] for a in arrays[1:]])
    scales=np.linalg.norm(directions,axis=0);normal=directions/scales
    coefficients=np.linalg.lstsq(normal,residual,rcond=1e-9)[0]/scales
    remaining=residual-directions@coefficients
    reports=[]
    for j,row in enumerate(rows[1:]):
        v=directions[:,j];c=float(v@residual/(v@v));rem=residual-c*v
        reports.append(dict(configuration=row['configuration'],individual_explained_fraction=float(1-rem@rem/(residual@residual)),
                            coefficient_for_diagnosis=c,joint_coefficient_for_diagnosis=float(coefficients[j])))
    inferred={}
    for j,row in enumerate(rows[1:]):
        for key,value in row['configuration'].items():
            base={'projection_alpha':.01,'direction_alpha':1000.}.get(key,0.)
            inferred[key]=float(base+coefficients[j]*(value-base))
    report=dict(scope='Offline linear diagnostic, not fitted model parameters or a selected training configuration.',
        full_residual_rms=float(np.sqrt(np.mean(residual**2))),linear_remaining_rms=float(np.sqrt(np.mean(remaining**2))),
        joint_explained_fraction=float(1-remaining@remaining/(residual@residual)),
        singular_values=np.linalg.svd(normal,compute_uv=False).tolist(),diagnostic_config_estimate=inferred,
        individual_diagnostics=sorted(reports,key=lambda r:r['individual_explained_fraction'],reverse=True))
    (out/'sensitivity_diagnosis.json').write_text(json.dumps(report,indent=2),'utf-8');print(json.dumps(report,indent=2))
