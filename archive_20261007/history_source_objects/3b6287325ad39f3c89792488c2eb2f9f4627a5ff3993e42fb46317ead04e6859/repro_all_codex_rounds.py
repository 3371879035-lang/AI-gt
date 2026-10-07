"""Re-run EVERY codex round script, back up its JSON, compare row-by-row. Honest scoreboard."""
import json, shutil, subprocess, sys, time
from pathlib import Path
R = Path(r'D:\AI+钢铁\research\overnight_20260929')
LOG = Path(r'Z:/logs/repro_codex_rounds.jsonl'); LOG.parent.mkdir(parents=True, exist_ok=True)
DONE = {l.split('\t')[0] for l in LOG.read_text(encoding='utf-8').splitlines()} if LOG.exists() else set()
scripts = sorted(p for p in R.glob('round*.py') if p.name.split('_')[0][5:].isdigit() or p.stem.startswith('round'))
print('round scripts found:', len(scripts), flush=True)
def rows(p):
    try: d = json.loads(Path(p).read_text(encoding='utf-8'))
    except Exception: return None
    for k in ('rows','folds','results'):
        if isinstance(d.get(k), list): return d[k]
    return None
def sig(x): return tuple(sorted((k, round(v,9) if isinstance(v,float) else str(v)) for k,v in x.items()))
for py in scripts:
    name = py.stem
    if name in DONE: continue
    js = R/(name + '.json'); bak = R/(name + '.ORIGINAL.json')
    t0 = time.time(); rec = dict(script=name)
    try:
        if js.exists() and not bak.exists(): shutil.copy2(js, bak)
        r = subprocess.run([sys.executable, str(py)], cwd=str(R), capture_output=True, text=True, timeout=3600)
        rec['rc'] = r.returncode; rec['seconds'] = round(time.time()-t0, 1)
        if r.returncode != 0:
            rec['status'] = 'run_failed'; rec['err'] = (r.stderr or '').strip()[-200:]
        else:
            a = rows(R/(name + '.json')); b = rows(bak) if bak.exists() else None
            if not a: rec['status'] = 'no_rows'
            elif not b: rec['status'] = 'no_baseline'
            else:
                same = sum(1 for x,y in zip(a,b) if sig(x)==sig(y))
                rec['status'] = 'exact' if same==len(b)==len(a) else ('partial' if same else 'mismatch')
                rec['rows_new'] = len(a); rec['rows_old'] = len(b); rec['identical'] = same
    except subprocess.TimeoutExpired:
        rec['status'] = 'timeout'; rec['seconds'] = round(time.time()-t0, 1)
    except Exception as e:
        rec['status'] = 'error'; rec['err'] = str(e)[:160]
    LOG.open('a', encoding='utf-8').write('%s\t%s\n' % (name, json.dumps(rec, ensure_ascii=False)))
    print(name, rec.get('status'), rec.get('seconds'), flush=True)
print('ALL ROUNDS PROCESSED', flush=True)
