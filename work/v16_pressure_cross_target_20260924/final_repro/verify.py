import argparse,hashlib
from pathlib import Path
import pandas as pd,numpy as np

EXPECTED_CANONICAL_SHA256='721376575c4b1d2771317046614295f60df0afc6a0ad33b86fb6b32136056459'

a=argparse.ArgumentParser()
a.add_argument('--generated',type=Path,required=True)
x=a.parse_args()
g=pd.read_csv(x.generated)
assert len(g)==322 and g.sample_id.is_unique
v=g[['pred_tap_iron','pred_tap_time_len']].to_numpy(float)
assert np.isfinite(v).all() and (v>0).all()
canonical=g.to_csv(index=False,float_format='%.8f').encode()
h=hashlib.sha256(canonical).hexdigest()
print({'rows':len(g),'canonical_8dp_sha256':h,'expected':EXPECTED_CANONICAL_SHA256})
assert h==EXPECTED_CANONICAL_SHA256
