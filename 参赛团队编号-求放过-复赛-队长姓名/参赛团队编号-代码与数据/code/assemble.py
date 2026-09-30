"""Result assembly: loads the frozen model artefacts and writes result.csv (322 rows).
Searches for the model folder next to this package so the official
"<编号>-模型文件" layout and the flat "model/" layout both work."""
import hashlib, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEEDS = [260927, 260928, 260931, 260932, 260933, 260934]
EXPECTED_SHA256 = "1716f4bad0db4424c33f5f97356b4a17241df95da66eaed946729a70f678837a"

def model_dir():
    for base in (HERE.parent, HERE.parent.parent):
        for cand in list(base.glob('*' + '模型文件')) + [base/'model']:
            if (cand/'experts').is_dir() and (cand/'mdv2_time.npz').exists():
                return cand
    raise FileNotFoundError('model folder not found (expected <编号>-模型文件/ or model/)')

MD = model_dir()

def iron_and_ids():
    import csv
    with (MD/'champion_iron.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    ids = [r['sample_id'] for r in rows]
    iron = np.array([float(r['pred_tap_iron']) for r in rows])
    if len(ids) != 322: raise ValueError('expected 322 rows')
    return ids, iron

def assemble(out_path=None):
    ids, iron = iron_and_ids()
    with np.load(MD/'mdv2_time.npz') as z: base = z['base_time']
    outs = []
    for s in SEEDS:
        with np.load(MD/'experts'/f'pred_{s}.npz') as z:
            arr = z['pred']
            if arr.shape != (322, 2): raise ValueError(f'bad expert shape: seed {s}')
            outs.append(arr)
    time = 0.5*base + 0.5*np.mean([e[:,1] for e in outs], axis=0)
    if not (np.isfinite(time).all() and (time > 0).all()): raise ValueError('invalid time')
    p = Path(out_path) if out_path else Path.cwd()/'result.csv'
    with open(p, 'w', newline='', encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\n')
        for sid, ir, tt in zip(ids, iron, time):
            f.write('%s,%.10f,%.10f\n' % (sid, ir, tt))
    return p

if __name__ == '__main__':
    p = assemble(sys.argv[1] if len(sys.argv) > 1 else None)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    print('wrote', p); print('sha256', h); print('matches submitted:', h == EXPECTED_SHA256)
