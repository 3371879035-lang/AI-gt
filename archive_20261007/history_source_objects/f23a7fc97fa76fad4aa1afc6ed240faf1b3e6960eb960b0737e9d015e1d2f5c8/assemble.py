"""Result assembly for 求放过_T2_6seed_ProductTime_322  (official 96.5116).
Loads the trained experts' frozen outputs + the frozen MDV2 time baseline, inserts
the champion iron column (unchanged), and writes result.csv.
No training, no randomness, no network."""
import hashlib, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent.parent          # package root
SEEDS = [260927, 260928, 260931, 260932, 260933, 260934]
EXPECTED_SHA256 = "1716f4bad0db4424c33f5f97356b4a17241df95da66eaed946729a70f678837a"

def load_experts():
    outs = []
    for s in SEEDS:
        p = HERE/'model'/'experts'/f'pred_{s}.npz'
        with np.load(p) as z:
            arr = z['pred']
            if arr.shape != (322, 2): raise ValueError(f'bad expert shape {p}')
            outs.append(arr)
    return outs

def iron_and_ids():
    import csv
    p = HERE/'model'/'champion_iron.csv'
    with p.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    ids = [r['sample_id'] for r in rows]
    iron = np.array([float(r['pred_tap_iron']) for r in rows])
    if len(ids) != 322: raise ValueError('expected 322 rows')
    return ids, iron

def assemble(out_path=None):
    ids, iron = iron_and_ids()
    with np.load(HERE/'model'/'mdv2_time.npz') as z: base = z['base_time']
    experts = load_experts()
    time = 0.5*base + 0.5*np.mean([e[:,1] for e in experts], axis=0)
    if not (np.isfinite(time).all() and (time > 0).all()): raise ValueError('invalid time')
    p = Path(out_path) if out_path else HERE/'result.csv'
    with open(p, 'w', newline='', encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\n')
        for sid, ir, tt in zip(ids, iron, time):
            f.write('%s,%.10f,%.10f\n' % (sid, ir, tt))
    return p

if __name__ == '__main__':
    p = assemble(sys.argv[1] if len(sys.argv) > 1 else None)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    print('wrote', p)
    print('sha256', h)
    print('matches submitted result:', h == EXPECTED_SHA256)
