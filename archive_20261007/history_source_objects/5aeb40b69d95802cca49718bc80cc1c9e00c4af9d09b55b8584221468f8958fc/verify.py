import argparse,hashlib
from pathlib import Path
import pandas as pd,numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
a=argparse.ArgumentParser();a.add_argument('--generated',type=Path,required=True);a.add_argument('--reference',type=Path,required=True);x=a.parse_args()
g=pd.read_csv(x.generated);r=pd.read_csv(x.reference)
if len(g)!=322 or not g.sample_id.is_unique:raise SystemExit('generated contract failed')
if g.sample_id.astype(str).tolist()!=r.sample_id.astype(str).tolist():raise SystemExit('sample IDs/order differ')
cols=['pred_tap_iron','pred_tap_time_len'];gv=g[cols].to_numpy(float);rv=r[cols].to_numpy(float)
if not np.isfinite(gv).all() or (gv<=0).any():raise SystemExit('invalid generated values')
d=np.abs(gv-rv)
print({'generated_sha256':sha(x.generated),'reference_sha256':sha(x.reference),'max_abs_diff':float(d.max()),'mean_abs_diff':float(d.mean())})
if d.max()>1.1e-9:raise SystemExit('numeric mismatch')
