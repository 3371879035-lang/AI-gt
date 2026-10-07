import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; MODEL=HERE.parent/'model'
def assemble(out=None):
    spec=json.loads((MODEL/'members.json').read_text(encoding='utf-8')); members=spec['members']
    with np.load(MODEL/'mdv2_time.npz',allow_pickle=False) as z: base=np.asarray(z['base_time'],float)
    times=[]
    for m in members:
        with np.load(MODEL/m['path'],allow_pickle=False) as z:
            a=np.asarray(z['pred'],float)
            if a.shape!=(322,2) or not np.isfinite(a).all() or not (a>0).all(): raise ValueError(m['path'])
            times.append(a[:,1])
    t=.5*base+.5*np.mean(times,axis=0)
    if base.shape!=(322,) or not np.isfinite(t).all() or not (t>0).all(): raise ValueError('invalid time')
    with (MODEL/'champion_iron.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    if len(rows)!=322: raise ValueError('parent iron row count')
    p=Path(out) if out else Path.cwd()/'result.csv'
    with p.open('w',newline='',encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\n')
        for row,tt in zip(rows,t): f.write(f"{row['sample_id']},{row['pred_tap_iron']},{tt:.10f}\n")
    return p
if __name__=='__main__':
    p=assemble(sys.argv[1] if len(sys.argv)>1 else None); print('wrote',p); print('sha256',hashlib.sha256(p.read_bytes()).hexdigest())
