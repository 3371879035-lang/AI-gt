"""Assemble T2-LN: Time = level-neutralised (0.5*MDV2 + 0.5*mean(12 selected members)); Iron byte-identical to champion."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; MODEL = HERE.parent/'model'
def assemble(out=None):
    members = json.loads((MODEL/'members.json').read_text(encoding='utf-8'))
    with np.load(MODEL/'mdv2_time.npz') as z: base = z['base_time'].copy()
    ts = []
    for m in members:
        with np.load(MODEL/'experts'/m['npz']) as z: ts.append(z['pred'][:, 1])
    raw = 0.5*base + 0.5*np.mean(ts, axis=0)
    ref = HERE.parent/'evidence'/'reference_t2_time.npy'
    t2 = np.load(ref) if ref.exists() else None
    if t2 is not None: raw = raw - (raw.mean() - t2.mean())
    rows = np.genfromtxt(MODEL/'champion_iron.csv', delimiter=',', dtype=None, encoding='utf-8', names=True)
    iron = np.array([float(x) for x in rows['pred_tap_iron']])
    with (MODEL/'champion_iron.csv').open(encoding='utf-8-sig') as f:
        ids = [l.split(',')[0] for l in f.read().splitlines()[1:]]
    p = Path(out) if out else Path.cwd()/'result.csv'
    with open(p, 'w', newline='', encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\n')
        for sid, ir, tt in zip(ids, iron, raw): f.write('%s,%.10f,%.10f\n' % (sid, ir, tt))
    return p
if __name__ == '__main__':
    q = assemble(sys.argv[1] if len(sys.argv) > 1 else None)
    print('wrote', q, hashlib.sha256(q.read_bytes()).hexdigest())
