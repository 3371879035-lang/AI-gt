import json
from pathlib import Path
import numpy as np

ROOT = Path(r'D:\AI+钢铁\research\overnight_20260929')
REPO = Path(r'D:\AI+钢铁\repro_repo')
SEEDS = [260927, 260928, 260931, 260932, 260933, 260934]
FOLDS = ('dev0', 'dev1', 'dev2')

def expert_path(fold, seed):
    p = REPO / f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/jobs/champion_expert_{seed}/prediction.npz'
    if not p.exists() and fold == 'dev2':
        p = REPO / f'work/structural_dream_20260927_r11_logsmooth/runs/dev2/jobs/champion_expert_{seed}/prediction.npz'
    return p

def time_col(path):
    with np.load(path) as z:
        return z['raw'][:, 1] if 'raw' in z.files else z['pred'][:, 1]

def mdv2(fold):
    p = REPO / f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/champion_development_reference.npz'
    if not p.exists() and fold == 'dev2':
        p = REPO / 'work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz'
    if p.exists():
        with np.load(p) as z:
            ref = z['pred'][:, 1]
    else:
        with np.load(REPO / f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/MATCHED.npz') as z:
            ref = z['baseline'][:, 1]
    old = np.mean([time_col(expert_path(fold, s)) for s in (260927, 260928)], axis=0)
    return 2.0 * ref - old

def target(fold):
    p = REPO / f'work/agent_dream_20260927_v4/evidence/r19b/{fold}/PROTOCOL.json'
    if not p.exists():
        p = REPO / 'work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json'
    with p.open(encoding='utf-8') as f:
        q = json.load(f)
    va = np.asarray(q['fold']['valid'], dtype=int)
    rows = []
    import csv
    with (REPO / 'work/v20y_final_20260926/data/train_samples.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    return np.asarray([float(rows[i]['tap_time_len']) for i in va])

def cached(tag, seed, fold):
    p = ROOT / 'pool' / f'{tag}__{seed}__{fold}.npz'
    with np.load(p) as z:
        return z['time']

members = [
    ('base', 260927), ('base', 260928), ('base', 260931), ('base', 260932), ('base', 260933), ('base', 260934),
    ('d3', 260931), ('w32', 260931), ('d4', 260932), ('p4', 260932), ('w32', 260932), ('d3', 260932),
]
for fold in FOLDS:
    y = target(fold)
    parent = 0.5 * mdv2(fold) + 0.5 * np.mean([cached('base', s, fold) for s in SEEDS], axis=0)
    cand = 0.5 * mdv2(fold) + 0.5 * np.mean([cached(t, s, fold) for t, s in members], axis=0)
    wp = np.abs(y - parent).sum() / np.abs(y).sum()
    wc = np.abs(y - cand).sum() / np.abs(y).sum()
    print(f'{fold} parent_wmape={wp:.9f} cand_wmape={wc:.9f} score_delta={50*(wp-wc):+.9f} mae_delta={np.abs(y-cand).mean()-np.abs(y-parent).mean():+.9f}')
