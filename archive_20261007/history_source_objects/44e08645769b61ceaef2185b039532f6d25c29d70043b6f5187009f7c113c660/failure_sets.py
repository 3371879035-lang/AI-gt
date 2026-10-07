import json, collections
from pathlib import Path
REPO = Path(r'D:\AI+钢铁\repro_repo'); ROOT = REPO/'work/repro_all_20260928'
MINE = ROOT/'local_runs'; CODEX = Path(r'X:\work\repro\gh\codex_cold')
cat = {t['key']: t for t in json.loads((ROOT/'CATALOGUE.json').read_text(encoding='utf-8'))['tasks']}
def status(d):
    out = {}
    for k in cat:
        p = d/k/'result.json'
        out[k] = json.loads(p.read_text(encoding='utf-8')).get('status') if p.exists() else 'MISSING'
    return out
m, c = status(MINE), status(CODEX)
print('mine :', dict(collections.Counter(m.values())))
print('codex:', dict(collections.Counter(c.values())))
print()
print('--- tasks I failed / did not complete ---')
for k, s in sorted(m.items()):
    if s != 'completed':
        lbl = cat[k].get('label','?')
        print('   %-9s %-58s codex=%s' % (s, lbl[:58], c.get(k)))
print()
print('--- tasks codex failed (and my status) ---')
n = 0
for k, s in sorted(c.items()):
    if s not in ('completed',):
        lbl = cat[k].get('label','?')
        print('   %-9s %-58s mine=%s' % (s, lbl[:58], m.get(k))); n += 1
print('   codex non-completed:', n)
