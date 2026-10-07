"""Compare generated predictions to the frozen reference; tolerance is explicit."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
p=argparse.ArgumentParser()
p.add_argument('--generated',required=True,type=Path)
p.add_argument('--reference',required=True,type=Path)
p.add_argument('--atol',type=float,default=1e-7)
a=p.parse_args()
g=pd.read_csv(a.generated);r=pd.read_csv(a.reference)
cols=['sample_id','pred_tap_iron','pred_tap_time_len']
if list(g.columns)!=cols or list(r.columns)!=cols:raise ValueError('wrong columns')
if not g.sample_id.is_unique or g.sample_id.tolist()!=r.sample_id.tolist():raise ValueError('ID/order mismatch')
x=g.iloc[:,1:].to_numpy(float);y=r.iloc[:,1:].to_numpy(float)
if not np.isfinite(x).all() or not np.isfinite(y).all() or (x<0).any():raise ValueError('nonfinite or negative values')
d=float(np.max(np.abs(x-y)))
if d>a.atol:raise ValueError(f'Prediction mismatch {d} > {a.atol}')
print(json.dumps({'status':'PASS','rows':len(g),'max_abs_diff':d,'atol':a.atol}))
