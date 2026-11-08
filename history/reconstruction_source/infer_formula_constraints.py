"""Offline parameter diagnosis constrained by historical training logs and CSV outputs."""
import runtime
from runtime import XT
from pathlib import Path
from scipy.linalg import null_space
import numpy as np,pandas as pd,json,joblib

if __name__=='__main__':
    root=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102');out=root/'formula_constraint_diagnosis';out.mkdir()
    source=root/'remaining_diagnosis/formula_checks'
    records=json.loads((source/'completed.json').read_text('utf-8'))['retained']
    arrays=[np.load(Path(v['directory'])/'predictions.npz')['q_test'] for v in records]
    model=joblib.load(root/'full_model/model.joblib');g=model.components(XT)[0]
    original=pd.read_csv(Path(__file__).parent/'reference_c17.csv').iloc[:,2].to_numpy()
    desired=-2*np.log(original/(model.base.predict(XT)[:,1]*np.exp(1.5*g)))
    d=desired-arrays[0];A=np.column_stack([v-arrays[0] for v in arrays[1:]])
    L=np.column_stack([np.array(v['log_errors'])-records[0]['log_errors'] for v in records[1:]])
    target=-np.array(records[0]['log_errors'])
    normalizer=np.sqrt(np.sum((A/1e-9)**2,axis=0)+np.sum((L/1e-11)**2,axis=0))
    an=A/normalizer;ln=L/normalizer
    particular=np.linalg.lstsq(ln,target,rcond=1e-10)[0];n=null_space(ln)
    theta=particular+n@np.linalg.lstsq(an@n,d-an@particular,rcond=1e-9)[0]
    constrained=theta/normalizer
    keep=np.array([0,1,2,4,5,6])
    c=np.zeros(7);norm=np.linalg.norm(A[:,keep],axis=0)
    c[keep]=np.linalg.lstsq(A[:,keep]/norm,d,rcond=1e-9)[0]/norm
    reports=[];configs=[]
    for name,beta in [('history_and_outputs',constrained),('outputs_without_energy',c)]:
        config={}
        for j,v in enumerate(records[1:]):
            for key,value in v['configuration'].items():
                base={'projection_alpha':.01,'direction_alpha':1000.}.get(key,0.)
                config[key]=float(base+beta[j]*(value-base))
        rem=d-A@beta
        reports.append(dict(name=name,configuration=config,predicted_q_rms=float(np.sqrt(np.mean(rem**2))),
            predicted_log_errors=(np.array(records[0]['log_errors'])+L@beta).tolist()))
        configs.append(config)
    (out/'diagnosis.json').write_text(json.dumps(reports,indent=2),'utf-8')
    (out/'candidate_configs.json').write_text(json.dumps(configs,indent=2),'utf-8')
    print(json.dumps(reports,indent=2))
