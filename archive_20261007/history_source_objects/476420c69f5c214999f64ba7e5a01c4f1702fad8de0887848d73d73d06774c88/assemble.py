"""Assemble T2-A06: parent = 0.5*MDV2 + 0.5*mean(6 base seeds); T = 0.4*parent + 0.6*mean(12 pool members),
then level-neutralised to the frozen champion time. Iron byte-identical to champion."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; MODEL = HERE.parent/'model'
def assemble(out=None):
    members = json.loads((MODEL/'members.json').read_text(encoding='utf-8'))
    with np.load(MODEL/'mdv2_time.npz') as z: mdv2 = z['base_time'].copy()
    def mean_of(role):
        a = []
        for m in members:
            if m['role'] == role:
                with np.load(MODEL/'experts'/m['npz']) as z: a.append(z['pred'][:, 1])
        return np.mean(a, axis=0)
    parent = 0.5*mdv2 + 0.5*mean_of('base6')
    raw = 0.4*parent + 0.6*mean_of('pool12')
    ref = HERE.parent/'evidence'/'reference_t2_time.npy'
    t2 = np.load(ref)
    raw = raw - (raw.mean() - t2.mean())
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
