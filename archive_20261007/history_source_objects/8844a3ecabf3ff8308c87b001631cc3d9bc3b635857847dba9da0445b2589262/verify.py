import argparse,hashlib
from pathlib import Path
import numpy as np,pandas as pd
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
a=argparse.ArgumentParser();a.add_argument('--generated',type=Path,required=True);a.add_argument('--reference',type=Path,required=True);x=a.parse_args()
g=pd.read_csv(x.generated);r=pd.read_csv(x.reference);assert g.sample_id.astype(str).tolist()==r.sample_id.astype(str).tolist()
d=np.abs(g[['pred_tap_iron','pred_tap_time_len']].to_numpy()-r[['pred_tap_iron','pred_tap_time_len']].to_numpy())
print({'max_abs_diff':float(d.max()),'mean_abs_diff':float(d.mean()),'generated_sha256':sha(x.generated),'reference_sha256':sha(x.reference)})
assert d.max()<1.1e-9
