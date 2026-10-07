import numpy as np
from pathlib import Path
ds=np.load(r'D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\dataset.npz',allow_pickle=True); y=ds['y'].astype(float)
pr=Path(r'D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\parents_w07'); p=Path(r'D:\AI+钢铁1\repro_repo\_stage\structural_dream_20260927_r20_mechanisms\runs')
for f in ('dev0','dev1','dev2'):
 z=np.load(p/f/'jobs'/'iron_oof5'/'prediction.npz'); idx=z['valid'].astype(int); pred=z['raw'].astype(float); q=np.load(pr/f/'predictions.npz'); tr=y[idx]; w=lambda a:np.abs(a-tr).sum(0)/np.abs(tr).sum(0); g=w(q['valid_pred'])-w(pred); print(f,g)
