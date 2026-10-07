"""T2-W07b: raw = 0.5*(0.7*MDV2 + 0.3*mean(base6)) + 0.5*mean(top16); level-neutralised; iron byte-identical."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; MODEL = HERE.parent/'model'
def mt(members, idxs):
    return np.stack([np.load(MODEL/'experts'/members[i]['npz'])['pred'][:, 1] for i in idxs]).mean(0)
def assemble(out=None):
    members = json.loads((MODEL/'members.json').read_text(encoding='utf-8'))
    roles = json.loads((MODEL/'roles.json').read_text(encoding='utf-8'))
    with np.load(MODEL/'mdv2_time.npz') as z: mdv2 = z['base_time'].copy()
    P = 0.7*mdv2 + 0.3*mt(members, roles['base6'])
    raw = 0.5*P + 0.5*mt(members, roles['top16'])
    t2 = np.load(HERE.parent/'evidence'/'reference_t2_time.npy')
    raw = raw - (raw.mean() - t2.mean())
    rows = np.genfromtxt(MODEL/'champion_iron.csv', delimiter=',', dtype=None, encoding='utf-8', names=True)
    ir = np.array([float(x) for x in rows['pred_tap_iron']])
    with (MODEL/'champion_iron.csv').open(encoding='utf-8-sig') as f:
        ids = [l.split(',')[0] for l in f.read().splitlines()[1:]]
    p = Path(out) if out else Path.cwd()/'result.csv'
    with open(p, 'w', newline='', encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\n')
        for sid, a, b in zip(ids, ir, raw): f.write('%s,%.10f,%.10f\n' % (sid, a, b))
    return p
if __name__ == '__main__':
    q = assemble(sys.argv[1] if len(sys.argv) > 1 else None)
    print('wrote', q, hashlib.sha256(q.read_bytes()).hexdigest())
