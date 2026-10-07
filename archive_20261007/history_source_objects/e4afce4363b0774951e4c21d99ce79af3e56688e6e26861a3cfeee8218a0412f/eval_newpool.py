import sys, json, time, glob
sys.path.insert(0, r"Z:\driver")
from _common import *
Z = Path("Z:/"); y_all = None
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]
# new members from the new pool
NEW = {}
for f in ('dev0','dev1','dev2'):
    for p in glob.glob(str(Z/'research'/'newpool'/'pool') + ('/*__%s.npz' % f)):
        tag_seed = Path(p).name.split('__')
        with np.load(p) as z: arr = z['time']
        NEW[(tag_seed[0], int(tag_seed[1]), f)] = arr
print('new member-fold arrays:', len(NEW))
old = [(m['tag'], m['seed']) for m in json.loads((Z/'research'/'lineUnion'/'T5_union29_kit'/'model'/'members.json').read_text(encoding='utf-8'))]
newkeys = sorted({(t, s) for (t, s, f) in NEW})
print('old members:', len(old), 'new members:', len(newkeys))
PM = {}   # (kind,key) -> per-fold arrays
for f in ('dev0','dev1','dev2'):
    PM[('old', f)] = {k: t_of(k[0], k[1], f) for k in old}
    PM[('new', f)] = {k: NEW.get((k[0], k[1], f)) for k in newkeys}
SUB = np.where(np.isfinite(parent_t))[0]
def evaluate(kind, k, a):
    pool_keys = old if kind == 'old' else (old + newkeys)
    b = {1: [], 2: [], 3: []}
    for seed in range(1, 7):
        bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
        order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
        for i in range(5):
            va = order[i::5]; tr = np.setdiff1d(SUB, va)
            sc = np.full(len(pool_keys), np.inf)
            for j, key in enumerate(pool_keys):
                fold_of_row = {}
                arrs_tr, arrs_va = [], []
                ok = True
                for f in ('dev0','dev1','dev2'):
                    src = PM[('old' if key in old else 'new', f)].get(key)
                    if src is None: ok = False; break
                    idx = np.asarray(folds[f]['valid'])
                    m_tr = np.isin(idx, tr); m_va = np.isin(idx, va)
                    if m_tr.any(): arrs_tr.append(src[m_tr])
                    if m_va.any(): arrs_va.append(src[m_va])
                if not ok or not arrs_tr: continue
                tr_pred = np.concatenate(arrs_tr)
                if len(tr_pred) == len(tr):
                    sc[j] = np.abs(tr_pred - y[tr]).mean()
            pick = np.argsort(sc)[:k]
            # build candidate on valid rows
            va_pred = []
            for key in [pool_keys[j] for j in pick]:
                for f in ('dev0','dev1','dev2'):
                    src = PM[('old' if key in old else 'new', f)].get(key)
                    if src is None: continue
                    idx = np.asarray(folds[f]['valid']); m_va = np.isin(idx, va)
                    if m_va.any(): va_pred.append((idx[m_va], src[m_va]))
            if not va_pred: return None
            agg = {}
            for idxs, vals in va_pred:
                for r, v in zip(idxs, vals): agg.setdefault(r, []).append(v)
            rows = np.array(sorted(agg)); pm = np.array([np.mean(agg[r]) for r in rows])
            cand = (1-a)*parent_t[rows] + a*pm
            lvl = float(np.mean(cand - parent_t[rows]))
            d = np.abs(y[rows]-(cand-lvl)) - np.abs(y[rows]-parent_t[rows])
            b[bucket].append(float(d.mean()))
    r = {'arm': '%s_k%d_a%.1f' % (kind, k, a),
         'sel_neg': int(sum(1 for x in b[1] if x < 0)), 'sel_mean': float(np.mean(b[1])),
         'conf_neg': int(sum(1 for x in b[2] if x < 0)), 'conf_mean': float(np.mean(b[2])),
         'test_neg': int(sum(1 for x in b[3] if x < 0)), 'test_mean': float(np.mean(b[3]))}
    r['gate'] = bool(r['sel_neg'] >= 8 and r['conf_neg'] >= 8 and r['test_neg'] >= 8)
    r['meets_S4'] = bool(r['gate'] and r['sel_mean'] <= -0.05 and r['conf_mean'] <= -0.05 and r['test_mean'] <= -0.05)
    return r
res = []
for kind in ('new',):
    for k in (8, 16):
        for a in (0.3, 0.5):
            r = evaluate(kind, k, a)
            if r: res.append(r); print(json.dumps(r))
with (Z/'research'/'newpool'/'eval_ledger.jsonl').open('a', encoding='utf-8') as fh:
    for r in res: fh.write(json.dumps(r)+'\n')
if res:
    best = min(res, key=lambda r: r['sel_mean'])
    print('BEST:', best['arm'], 'sel=%+.5f conf=%+.5f test=%+.5f gate=%s S4=%s' % (best['sel_mean'], best['conf_mean'], best['test_mean'], best['gate'], best['meets_S4']))
else:
    print('no evaluation produced (new members incomplete?)')

