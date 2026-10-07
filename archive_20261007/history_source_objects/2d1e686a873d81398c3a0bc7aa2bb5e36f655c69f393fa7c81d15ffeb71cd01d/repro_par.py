"""Parallel two-pass reproduction of every codex round script.
Pass 1: rerun vs its recorded JSON.  Pass 2: rerun again vs pass-1 JSON (run-to-run stability)."""
import json, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R = Path(r'D:\AI+钢铁\research\overnight_20260929')
OUT = Path(r'Z:/logs/repro_par.jsonl'); OUT.parent.mkdir(parents=True, exist_ok=True)
done = set()
if OUT.exists():
    for l in OUT.read_text(encoding='utf-8').splitlines():
        if '\t' in l: done.add(l.split('\t')[0])
def rows(p):
    try: d = json.loads(Path(p).read_text(encoding='utf-8'))
    except Exception: return None
    for k in ('rows','folds','results'):
        if isinstance(d.get(k), list): return d[k]
    return None
def sig(x): return tuple(sorted((k, round(v,9) if isinstance(v,float) else str(v)) for k,v in x.items()))
def run(py):
    t0 = time.time()
    r = subprocess.run([sys.executable, str(py)], cwd=str(R), capture_output=True, text=True, timeout=3600)
    return r.returncode, round(time.time()-t0, 1), (r.stderr or '')[-160:]
def one(py):
    name = py.stem; js = R/(name + '.json'); orig = R/(name + '.ORIGINAL.json'); run1 = R/(name + '.RUN1.json')
    rec = dict(script=name)
    try:
        if js.exists() and not orig.exists(): shutil.copy2(js, orig)
        rc, sec, err = run(py)
        rec.update(rc1=rc, sec1=sec)
        if rc != 0:
            rec['status1'] = 'run_failed'; rec['err1'] = err
        else:
            if js.exists() and not run1.exists(): shutil.copy2(js, run1)
            a, b = rows(js), rows(orig)
            rec['status1'] = ('exact' if a and b and len(a)==len(b) and all(sig(x)==sig(y) for x,y in zip(a,b)) else
                              ('mismatch' if a and b else 'no_rows'))
            # pass 2 (stability)
            rc2, sec2, err2 = run(py)
            rec.update(rc2=rc2, sec2=sec2)
            c = rows(js)
            run1a = rows(run1)
            rec['status2'] = ('stable' if rc2 == 0 and run1a and c and len(c)==len(run1a) and all(sig(x)==sig(y) for x,y in zip(c,run1a)) else
                              ('unstable' if rc2 == 0 and run1a and c else 'n/a'))
    except subprocess.TimeoutExpired:
        rec['status1'] = 'timeout'
    except Exception as e:
        rec['status1'] = 'error'; rec['err1'] = str(e)[:140]
    OUT.open('a', encoding='utf-8').write('%s\t%s\n' % (name, json.dumps(rec, ensure_ascii=False)))
    print('%-38s pass1=%-10s pass2=%-9s %.0fs+%.0fs' % (name, rec.get('status1'), rec.get('status2','-'), rec.get('sec1',0), rec.get('sec2',0)), flush=True)
    return rec
scripts = sorted(p for p in R.glob('round*.py') if p.stem not in done)
print('targets:', len(scripts), 'already done:', len(done), flush=True)
with ThreadPoolExecutor(max_workers=6) as ex: list(ex.map(one, scripts))
print('PARALLEL REPRO DONE', flush=True)
