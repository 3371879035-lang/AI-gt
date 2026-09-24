import argparse,hashlib
from pathlib import Path
import pandas as pd,numpy as np
EXPECTED='221e665630b79a7d263c9c52a116a83b6a10daf18bf3309203bcc174db317c76'
a=argparse.ArgumentParser();a.add_argument('--generated',type=Path,required=True);x=a.parse_args()
g=pd.read_csv(x.generated);assert len(g)==322 and g.sample_id.is_unique
v=g[['pred_tap_iron','pred_tap_time_len']].to_numpy(float);assert np.isfinite(v).all() and (v>0).all()
canonical=g.to_csv(index=False,float_format='%.8f').encode();h=hashlib.sha256(canonical).hexdigest()
print({'rows':len(g),'canonical_8dp_sha256':h,'expected':EXPECTED});assert h==EXPECTED
