import json, shutil, subprocess, sys, time
from pathlib import Path
R = Path(r'D:\AI+钢铁\research\overnight_20260929')
# 1) reproduce round27 variance gate
name = 'round27_variance_gate'
py = R/(name + '.py'); js = R/(name + '.json')
print('script exists:', py.exists(), 'recorded:', js.exists())
if js.exists(): shutil.copy2(js, R/(name + '.ORIGINAL.json'))
if py.exists():
    t0 = time.time()
    r = subprocess.run([sys.executable, str(py)], cwd=str(R), capture_output=True, text=True, timeout=2400)
    print('rc=%s  %.0fs' % (r.returncode, time.time()-t0))
    if r.returncode != 0: print('stderr:', r.stderr.strip()[-300:])
    def rows(p):
        d = json.loads(Path(p).read_text(encoding='utf-8'))
        for k in ('rows','folds','results'):
            if isinstance(d.get(k), list): return d[k]
        return []
    a = rows(R/(name+'.json')); b = rows(R/(name+'.ORIGINAL.json'))
    def sig(x): return tuple(sorted((k, round(v,9) if isinstance(v,float) else str(v)) for k,v in x.items()))
    print('rows new/orig=%d/%d  identical=%d' % (len(a), len(b), sum(1 for x,y in zip(a,b) if sig(x)==sig(y))))
    for x, y in list(zip(a,b))[:4]:
        d = [(k, x.get(k), y.get(k)) for k in x if isinstance(x.get(k),(int,float)) and 'delta' in k.lower()]
        print('   fold=%s %s' % (x.get('fold'), ' | '.join('%s new=%.6f orig=%.6f'%(k,p,q) for k,p,q in d[:2])))
# 2) protocol identity check: are codex folds the same three folds I use?
p7 = R/'round7_seed_disjoint.json'
d7 = json.loads(p7.read_text(encoding='utf-8'))
print()
print('round7 top keys:', [k for k in d7][:12])
rows7 = d7.get('rows') or []
folds = {}
for r in rows7:
    f = r.get('fold'); 
    for k in ('valid_n','n_valid','train_n','valid_size'):
        if k in r: folds.setdefault(f,{})[k]=r[k]
print('round7 fold metadata:', folds)
sub = d7.get('fold_contract') or d7.get('protocol') or d7.get('folds')
print('round7 contract key present:', bool(sub))
if isinstance(sub, dict): print('   ', {k: (str(v)[:60]) for k,v in list(sub.items())[:6]})
