from pathlib import Path
import ast
p = Path(r'Z:/driver/lineD.py'); t = p.read_text(encoding='utf-8-sig')
old = """    rng = np.random.default_rng(7000 + k)
    tr_idx = np.asarray(FOLDS[fold]['train'])
    rows = rng.choice(tr_idx, size=int(0.85*len(tr_idx)), replace=False)
    feats = sorted(rng.choice(len(NAMES), size=8, replace=False))
    names = [NAMES[i] for i in feats]
    rec = json.loads(json.dumps(BASE))
    if not all(n in names for n in rec['input_features']):
        names = list(rec['input_features'])[:6] + [NAMES[i] for i in feats[:4]]
        names = list(dict.fromkeys(names)); feats = [NAMES.index(n) for n in names]
    rec['input_features'] = names
    rec['pair_names'] = [p for p in rec['pair_names'] if p[0] in names and p[1] in names]"""
new = """    rng = np.random.default_rng(7000 + k)
    tr_idx = np.asarray(FOLDS[fold]['train'])
    rows = rng.choice(tr_idx, size=int(0.85*len(tr_idx)), replace=False)
    core6 = sorted({n for pr in BASE['pair_names'] for n in pr})
    rest = [n for n in NAMES if n not in core6]
    pick = set(core6) | set(rng.choice(rest, size=2, replace=False))
    names = [n for n in NAMES if n in pick]
    feats = [NAMES.index(n) for n in names]
    rec = json.loads(json.dumps(BASE))
    rec['input_features'] = names
    rec['pair_names'] = [pr for pr in rec['pair_names'] if pr[0] in names and pr[1] in names]"""
assert old in t, 'block not found'
t = t.replace(old, new)
ast.parse(t)
p.write_text(t, encoding='utf-8')
print('lineD patched: keep declared pairs, sample 2 extra features')
