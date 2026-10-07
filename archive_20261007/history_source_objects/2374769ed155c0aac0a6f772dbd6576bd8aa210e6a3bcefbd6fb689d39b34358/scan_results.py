from pathlib import Path
import json, datetime

root = Path(r'D:\AI+钢铁4\research\overnight_cpu_20261005')
cut = datetime.datetime(2026, 10, 4, 23, 0)
files = [p for p in root.rglob('*.json') if datetime.datetime.fromtimestamp(p.stat().st_mtime) >= cut and ('RESULT' in p.name.upper() or 'result' in p.name.lower())]

def walk(x, path=''):
    if isinstance(x, dict):
        yield path, x
        for k, v in x.items():
            yield from walk(v, path + '/' + str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from walk(v, path + f'/{i}')

rows = []
keys = {'outer_gain', 'gain', 'outer_gains', 'candidate_gain', 'delta_vs_parent', 'wmape_gain', 'outer_delta'}
for p in files:
    try:
        z = json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        continue
    gains = []
    for path, obj in walk(z):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in keys and isinstance(v, list) and len(v) >= 2 and all(isinstance(a, (int, float)) for a in v[:2]):
                    gains.append((path + '/' + k, [float(a) for a in v[:2]]))
    if gains:
        pref = [g for g in gains if g[0].endswith('/outer_gain')]
        rows.append({'path': str(p), 'mtime': datetime.datetime.fromtimestamp(p.stat().st_mtime).isoformat(), 'status': z.get('status') if isinstance(z, dict) else None, 'gains': pref or gains})

out = root / 'audit_program_capsule_provenance_20261005' / 'RESULT_SCAN.json'
out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(rows, ensure_ascii=False, indent=2))
