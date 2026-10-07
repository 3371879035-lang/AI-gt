import json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'paths.json').read_text('utf-8'))
TIME=Path(P['package'])/'AIC-2026-53177580-模型文件'/'time'
keys=json.loads((TIME/'expert_keys.json').read_text('utf-8'))
with np.load(TIME/'experts_full_time.npz',allow_pickle=False) as z: pool=z['pool']
checks=[]
for i,key in enumerate(keys):
    f=ROOT/'full_work'/'experts'/('%s_%s_%s.npy'%tuple(key))
    if f.exists(): checks.append((np.load(f,allow_pickle=False),pool[i]))
for seed in range(500001,500041):
    f=ROOT/'full_work'/'experts'/('poolT_base_%d.npy'%seed)
    if f.exists(): checks.append((np.load(f,allow_pickle=False),np.load(TIME/'poolT'/('t_%d.npy'%seed),allow_pickle=False)))
d={'time':time.time(),'checked':len(checks),'expected':181,'exact':sum(np.array_equal(a,b) for a,b in checks),
'max_abs_delta':max((float(np.abs(a-b).max()) for a,b in checks),default=None),'partial':len(checks)!=181}
print(json.dumps(d))
