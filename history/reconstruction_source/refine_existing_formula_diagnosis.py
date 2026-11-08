"""Offline identification of the same six scalar formula settings, after fits."""
import runtime
from runtime import XT
from pathlib import Path
from scipy.optimize import linprog
from scipy.sparse import csr_matrix,eye,hstack,vstack
import numpy as np,pandas as pd,json,joblib

root=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102')
source=root/'formula_refinement_sensitivity'
records=json.loads((source/'completed.json').read_text('utf-8'))['retained']
steps=json.loads((root/'formula_refinement_steps.json').read_text('utf-8'))
arrays=[np.load(Path(r['directory'])/'predictions.npz')['q_test'] for r in records]
model=joblib.load(root/'formula_output_refit/model.joblib')
prefix=model.base.predict(XT)[:,1]*np.exp(1.5*model.components(XT)[0])
predictions=[prefix*np.exp(-.5*q) for q in arrays]
reference=pd.read_csv(runtime.ROOT/'reference_c17.csv').iloc[:,2].to_numpy()
# Scale errors by 1e-8 minutes so the linear programmes retain useful precision.
error=(predictions[0]-reference)/1e-8
matrix=np.column_stack([(p-predictions[0])/1e-8 for p in predictions[1:]])
least_squares=np.linalg.lstsq(matrix,-error,rcond=1e-9)[0]
n,k=matrix.shape
absolute=linprog(np.r_[np.zeros(k),np.ones(n)],
    A_ub=vstack([hstack([csr_matrix(matrix),-eye(n)]),hstack([-csr_matrix(matrix),-eye(n)])]).tocsr(),
    b_ub=np.r_[-error,error],bounds=[(-2,2)]*k+[(0,None)]*n,method='highs')
maximum=linprog(np.r_[np.zeros(k),1.],A_ub=np.vstack([np.c_[matrix,-np.ones(n)],np.c_[-matrix,-np.ones(n)]]),
    b_ub=np.r_[-error,error],bounds=[(-2,2)]*k+[(0,None)],method='highs')
assert absolute.success and maximum.success
rows=[];configs=[]
for name,change in [('squared_error',least_squares),('absolute_error',absolute.x[:k]),('maximum_error',maximum.x[:k])]:
    config=dict(records[0]['configuration'])
    for (key,step),value in zip(steps.items(),change):config[key]+=float(step*value)
    projected=error+matrix@change
    rows.append(dict(criterion=name,normalized_change=change.tolist(),configuration=config,
        linear_estimated_mean_seconds=float(abs(projected).mean()*6e-7),linear_estimated_max_seconds=float(abs(projected).max()*6e-7)))
    configs.append(config)
(source/'next_configs.json').write_text(json.dumps(configs,indent=2),'utf-8')
(source/'offline_refinement.json').write_text(json.dumps(dict(scope='Offline scalar configuration diagnosis; no recovered direction or output correction is exported.',
    scalar_parameters=list(steps),current_mean_seconds=float(abs(error).mean()*6e-7),
    current_max_seconds=float(abs(error).max()*6e-7),candidates=rows),indent=2),'utf-8')
print(json.dumps(rows,indent=2))
