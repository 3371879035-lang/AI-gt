import json, math, hashlib, zipfile
from pathlib import Path
import numpy as np
POOL = Path(r'Z:\research\overnight_20260929_new\pool')
REPO = Path(r'Z:\repro_repo')
def time_of(tag, seed, fold):
    f = POOL/f'{tag}__{seed}__{fold}.npz'
    if f.exists():
        with np.load(f) as z: return z['time']
    f2 = Path(r'X:\research\overnight_20260929\pool')/f'{tag}__{seed}__{fold}.npz'
    if f2.exists():
        with np.load(f2) as z: return z['time']
    return None
FOLDS = {}
for f, src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
               ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
               ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[f] = json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
import csv
with (REPO/'work/v20y_final_20260926/data/train_samples.csv').open(encoding='utf-8-sig', newline='') as fh:
    Y = np.array([[float(r['tap_iron']), float(r['tap_time_len'])] for r in csv.DictReader(fh)])
B6 = [('base',s) for s in (260927,260928,260931,260932,260933,260934)]
COMBOS = {
 'T4a 8seed w24':      B6 + [('w24',260931),('w24',260932)],
 'T4b 8seed d3':       B6 + [('d3',260931),('d3',260932)],
 'T4c 10seed w24+d3':  B6 + [('w24',260931),('w24',260932),('d3',260931),('d3',260932)],
 'T4d 12seed w24+d3+p2': B6 + [('w24',260931),('w24',260932),('d3',260931),('d3',260932),('p2',260931),('p2',260932)],
}
def agg(members, fold):
    a = [time_of(t,s,fold) for t,s in members]
    if any(x is None for x in a): return None
    return np.mean(a, axis=0)
def paired(members, fold):
    m = agg(members, fold); p = agg(B6, fold)
    if m is None or p is None: return None, None
    y = Y[FOLDS[fold]['valid']][:,1]
    d = np.abs(y-m) - np.abs(y-p)
    return float(d.mean()), float(d.std(ddof=1)/math.sqrt(len(d)))
print('%-22s %-31s %s' % ('candidate','dev0  (dMAE s, t)','dev1                  dev2'))
for name, mem in COMBOS.items():
    cells = []
    for fold in ('dev0','dev1','dev2'):
        d, se = paired(mem, fold)
        cells.append('NA' if d is None else '%+.5f (t%+.2f)' % (d, d/se if se else 0))
    print('%-22s %s   %s   %s' % (name, cells[0], cells[1], cells[2]))
print()
print('sanity: parent vs itself')
for fold in ('dev0','dev1','dev2'):
    d, se = paired(B6, fold); print('  ', fold, d)
print()
for p in sorted(Path(r'Z:/').glob('*T4*_322_submission.zip')):
    print('%-52s %7d  sha256=%s' % (p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()[:16]))
for k in sorted((Path(r'Z:/research')).glob('T4*_kit')):
    print('kit:', k.name, 'members.json:', (k/'model'/'members.json').exists())
