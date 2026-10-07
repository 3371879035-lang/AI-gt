import json, shutil, subprocess, sys, time
from pathlib import Path
R = Path(r'D:\AI+钢铁\research\overnight_20260929')
targets = ['round7_seed_disjoint', 'round23_rg_ratio_portfolio']
for name in targets:
    py = R/(name + '.py'); js = R/(name + '.json')
    if not py.exists():
        print(name, 'script missing'); continue
    if js.exists():
        shutil.copy2(js, R/(name + '.ORIGINAL.json'))
    t0 = time.time()
    r = subprocess.run([sys.executable, str(py)], cwd=str(R), capture_output=True, text=True, timeout=1800)
    dt = time.time() - t0
    print('=== %s  rc=%s  %.0fs' % (name, r.returncode, dt))
    if r.returncode != 0:
        print('   stderr tail:', r.stderr.strip()[-260:]); continue
    def rows(p):
        try: d = json.loads(Path(p).read_text(encoding='utf-8'))
        except Exception: return None
        for k in ('rows', 'folds', 'results'):
            if isinstance(d.get(k), list): return d[k]
        return None
    new = rows(R/(name + '.json')); old = rows(R/(name + '.ORIGINAL.json'))
    if not new or not old:
        print('   rows not comparable (new=%s old=%s)' % (bool(new), bool(old))); continue
    def key(rw):
        return tuple(sorted((k, str(v)[:24]) for k, v in rw.items() if any(t in k.lower() for t in ('fold','delta','mae','wmape'))))
    same = [key(a) == key(b) for a, b in zip(new, old)]
    print('   folds compared: %d   identical: %d' % (len(same), sum(same)))
    for a, b in zip(new, old):
        da = a.get('score_delta_vs_r25', a.get('score_delta'))
        db = b.get('score_delta_vs_r25', b.get('score_delta'))
        print('      fold=%s  new=%s  recorded=%s' % (a.get('fold', '?'), ('%+.6f' % da) if isinstance(da, (int, float)) else da,
                                                      ('%+.6f' % db) if isinstance(db, (int, float)) else db))
