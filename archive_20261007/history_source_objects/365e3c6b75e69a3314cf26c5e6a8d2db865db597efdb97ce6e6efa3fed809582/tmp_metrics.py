import numpy as np,json
from pathlib import Path
ds=np.load(r'D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\dataset.npz',allow_pickle=True)
y=ds['y'].astype(float)
pr=json.loads(Path(r'D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\protocol.json').read_text())
root=Path(r'D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package\parents_w07')
for f in ('dev0','dev1','dev2'):
 tr=np.array(pr['splits'][f]['train']); q=np.load(root/f/'predictions.npz'); e=np.abs(q['train_oof']-y[tr]); print(f,e.sum(0)/np.abs(y[tr]).sum(0))
