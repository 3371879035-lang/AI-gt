import json, collections
from pathlib import Path
import numpy as np
REPO = Path(r'D:\AI+钢铁\repro_repo')
ROOT = REPO/'work/repro_all_20260928'
MINE = ROOT/'local_runs'
CODEX = Path(r'X:\work\repro\gh\codex_cold')
cat = json.loads((ROOT/'CATALOGUE.json').read_text(encoding='utf-8'))
def find_original(t):
    op = t.get('original_prediction')
    if op and (REPO/op).exists(): return REPO/op
    parts = (t.get('label') or '').split('__')
    if len(parts) >= 3:
        stage, fold = parts[0], parts[1]; jid = '__'.join(parts[2:])
        cands = [REPO/'work'/stage/'runs'/fold/'jobs'/jid/'prediction.npz']
        for hp in REPO.glob('work/agent_dream_*'):
            cands += list((hp/'evidence').glob(f'*/{fold}/jobs/{jid}/prediction.npz'))
        for c in cands:
            if c.exists(): return c
    return None
def raw(p):
    try:
        with np.load(p) as z:
            if 'raw' in z.files: return z['raw']
            if 'pred' in z.files: return z['pred']
    except Exception: return None
    return None
stats = collections.defaultdict(lambda: collections.Counter())
per_stage = collections.defaultdict(lambda: [0,0,0.0,0,0,0.0])  # n,codex_bit,codex_max,mine_bit,mine_max
detail = []
for t in cat['tasks']:
    k = t['key']; stage = (t.get('label') or '?').split('__')[0]
    cp = CODEX/k/'prediction.npz'; mp = MINE/k/'prediction.npz'
    ov = find_original(t)
    if ov is None: stats['no_original'][stage] += 1; continue
    old = raw(ov)
    if old is None: stats['bad_original'][stage] += 1; continue
    stats['comparable'][stage] += 1
    c = raw(cp) if cp.exists() else None
    m = raw(mp) if mp.exists() else None
    s = per_stage[stage]
    if c is not None and c.shape == old.shape:
        d = np.abs(c-old); s[1] += int(np.array_equal(c, old)); s[2] = max(s[2], float(d.max())); s[0] += 1
    if m is not None and m.shape == old.shape:
        d = np.abs(m-old); s[4] += int(np.array_equal(m, old)); s[5] = max(s[5], float(d.max())); s[3] += 1
    if c is not None and m is not None and c.shape == m.shape:
        detail.append((stage, t.get('label',''), float(np.abs(c-m).max()), float(np.abs(c-m).mean())))
print('=== coverage ===')
tot_comparable = sum(stats['comparable'].values())
print('tasks with a locally available frozen original:', tot_comparable)
print('tasks without original:', sum(stats['no_original'].values()))
print()
print('=== same task, three columns: Codex GitHub-runner cold replay vs my local replay vs original ===')
print('%-42s %4s %8s %9s %8s %9s' % ('stage','n','codex_bit','codex_max','mine_bit','mine_max'))
for s in sorted(per_stage):
    v = per_stage[s]
    print('%-42s %4d %8d %9.3g %8d %9.3g' % (s[:42], v[0], v[1], v[2], v[4], v[5]))
tot = [sum(per_stage[s][i] for s in per_stage) for i in range(6)]
print('%-42s %4d %8d %9.3g %8d %9.3g' % ('TOTAL', tot[0], tot[1], tot[2], tot[4], tot[5]))
if detail:
    mc = np.array([d[2] for d in detail]); mm = np.array([d[3] for d in detail])
    print()
    print('codex-vs-mine prediction difference over %d tasks: max|d| median %.3g  worst %.3g ; mean|d| median %.3g worst %.3g' % (
        len(detail), np.median(mc), mc.max(), np.median(mm), mm.max()))
