"""Feasibility test of the STACKED combo: Dream pool -> RRSI weights -> PC state iteration.
Stage C is the only untested layer: a hierarchical inference model anchored on the STAGE-A/B output,
trained inside each fold (4-fold inner CV so every row is scored out-of-sample), K=0 vs K=3 same weights.
No true Time is used at inference; the iteration minimises only reconstruction + inter-layer errors."""
import os, json, math, time, csv
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np, torch, torch.nn as nn
Z = Path('Z:/'); REPO = Z/'repro_repo'; ROOT = Z/'research'/'linePC2'; ROOT.mkdir(parents=True, exist_ok=True)
POOLS = [Z/'research'/'overnight_20260929_new'/'pool', Path('X:/research/overnight_20260929/pool'), Z/'research'/'a4'/'pool', Z/'research'/'a3'/'pool']
def time_of(tag, seed, fold):
    q = '%s__%s__%s.npz' % (tag, seed, fold)
    for p in POOLS:
        if (p/q).exists():
            with np.load(p/q) as z: return z['time']
    return None
FOLDS = {}
for fold, src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
                  ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
                  ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[fold] = json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
with (REPO/'work/v20y_final_20260926/data/train_samples.csv').open(encoding='utf-8-sig', newline='') as fh:
    Y = np.array([[float(r['tap_iron']), float(r['tap_time_len'])] for r in csv.DictReader(fh)])
hdr = (REPO/'work/v20y_final_20260926/data/train_features.csv').read_text(encoding='utf-8').splitlines()[0].split(',')[1:]
NAMES = hdr; FEAT = np.genfromtxt(REPO/'work/v20y_final_20260926/data/train_features.csv', delimiter=',', dtype=float, skip_header=1)[:, 1:]
rec = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
IDX = [NAMES.index(n) for n in rec['input_features'] if n in NAMES]; X = FEAT[:, IDX]
members = json.loads((Z/'research'/'lineUnion'/'T5_union29_kit'/'model'/'members.json').read_text(encoding='utf-8'))
MS = [(m['tag'], m['seed']) for m in members]
B6 = [('base', s) for s in (260927,260928,260931,260932,260933,260934)]
FL = ('dev0','dev1','dev2')
def LOG(m):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), m), flush=True)
    (ROOT/'linePC2_history.jsonl').open('a', encoding='utf-8').write(json.dumps({'t': time.strftime('%F %T'), 'msg': m}, ensure_ascii=False)+'\n')
def stack(ms, f): return np.stack([time_of(t, s, f) for t, s in ms])
def y_of(f): return Y[FOLDS[f]['valid']][:, 1]
def fold_rows(f): return np.asarray(FOLDS[f]['valid'])
parent = {f: stack(B6, f).mean(0) for f in FL}
dream = {f: stack(MS, f).mean(0) for f in FL}
def fit_w(A, ys, shrink=0.5):
    from scipy.optimize import minimize
    Xm = np.concatenate([a.T for a in A], 0); yy = np.concatenate(ys, 0); n = Xm.shape[1]
    def loss(z):
        w = np.exp(z - z.max()); w /= w.sum(); return float(np.abs(yy - Xm @ w).mean())
    r = minimize(loss, np.zeros(n), method='Powell', options={'maxiter': 4000, 'xtol': 1e-4, 'ftol': 1e-6})
    w = np.exp(r.x - r.x.max()); w /= w.sum(); return (1-shrink)*w + shrink*np.full(n, 1.0/n)
rrsi = {}
for hold in FL:
    tr = [f for f in FL if f != hold]
    w = fit_w([stack(MS, f) for f in tr], [y_of(f) for f in tr], 0.5)
    rrsi[hold] = stack(MS, hold).T @ w
def dmae(pred, f, ref):
    y = y_of(f); d = np.abs(y-pred) - np.abs(y-ref)
    return float(d.mean()), float(d.std(ddof=1)/math.sqrt(len(d)))
H1, H2 = 16, 8
class Hier(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.e1 = nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Linear(32, H1), nn.Tanh())
        self.e2 = nn.Sequential(nn.Linear(H1, 16), nn.GELU(), nn.Linear(16, H2), nn.Tanh())
        self.g1 = nn.Linear(H1, d); self.g2 = nn.Linear(H2, H1)
        self.head = nn.Sequential(nn.Linear(H1 + H2 + d, 24), nn.GELU(), nn.Linear(24, 1))
    def states(self, x):
        z1 = self.e1(x); return z1, self.e2(z1)
    def err(self, x, z1, z2, lmb=0.5):
        z1_0, z2_0 = self.states(x)
        return 0.5*((x - self.g1(z1))**2).mean() + 0.5*((z1 - self.g2(z2))**2).mean() + 0.5*lmb*((z2 - z2_0)**2).mean()
    def infer(self, x, K=3, lr=0.2):
        z1, z2 = self.states(x)
        if K == 0: return z1, z2
        z1 = z1.detach().clone().requires_grad_(True); z2 = z2.detach().clone().requires_grad_(True)
        for _ in range(K):
            e = self.err(x, z1, z2); g1_, g2_ = torch.autograd.grad(e, (z1, z2))
            z1 = (z1 - lr*g1_).detach().requires_grad_(True); z2 = (z2 - lr*g2_).detach().requires_grad_(True)
        return z1, z2
    def forward(self, x, t0, K=3):
        z1, z2 = self.infer(x, K)
        r = self.head(torch.cat([z1, z2, x], 1)).squeeze(1)
        return t0*torch.exp(torch.clamp(r, -0.5, 0.5)), z1, z2
class Plain(nn.Module):
    def __init__(self, d):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d, 40), nn.GELU(), nn.Linear(40, 24), nn.GELU(), nn.Linear(24, 1))
    def forward(self, x, t0, K=0):
        return t0*torch.exp(torch.clamp(self.net(x).squeeze(1), -0.5, 0.5)), None, None
def inner_cv(fold, kind, anchor, seed=260927, epochs=200, nsplit=4, rng_seed=717):
    rows = fold_rows(fold); y = y_of(fold); t0 = anchor[fold]
    rng = np.random.RandomState(rng_seed); chunks = np.array_split(rng.permutation(len(rows)), nsplit)
    out = {K: np.zeros(len(rows)) for K in (0, 3)}
    for i in range(nsplit):
        te = chunks[i]; tr = np.concatenate([chunks[j] for j in range(nsplit) if j != i])
        mu, sd = X[rows[tr]].mean(0), X[rows[tr]].std(0)+1e-9
        xt = torch.tensor((X[rows[tr]]-mu)/sd, dtype=torch.float32); xe = torch.tensor((X[rows[te]]-mu)/sd, dtype=torch.float32)
        ym = y[tr].mean()
        yt = torch.tensor(y[tr]/ym, dtype=torch.float32); t0t = torch.tensor(t0[tr]/ym, dtype=torch.float32); t0e = torch.tensor(t0[te], dtype=torch.float32)
        torch.manual_seed(seed + i)
        m = Hier(X.shape[1]) if kind == 'hier' else Plain(X.shape[1])
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
        for ep in range(epochs):
            m.train(); opt.zero_grad()
            pred, z1, z2 = m(xt, t0t, 3)
            loss = (pred - yt).abs().mean()
            if kind == 'hier': loss = loss + 0.1*m.err(xt, z1, z2)
            loss.backward(); opt.step()
        m.eval()
        for K in (0, 3):
            with torch.enable_grad():
                p, _, _ = m(xe, t0e, K)
            out[K][te] = p.detach().numpy()
    return out
LOG('STACK TEST: stage A = union29 dream pool; stage B = RRSI shrunk weights (off-fold); stage C = hierarchical PC iteration, K=0 vs K=3, anchored on A/B output.')
for tag, anchor in (('A_dream_equal', dream), ('A+B_rrsi', rrsi)):
    base = {f: dmae(anchor[f], f, parent[f]) for f in FL}
    LOG('%s vs parent: d=(%+.5f,%+.5f,%+.5f)' % (tag, base['dev0'][0], base['dev1'][0], base['dev2'][0]))
    for kind in ('hier',):
        t = time.time(); res = inner_cv(FL[0], kind, anchor)
        for f in FL[1:]:
            r2 = inner_cv(f, kind, anchor)
            for K in r2: res[K] = np.concatenate([res[K], r2[K]]) if False else res[K]
        # proper per-fold aggregation
        per = {}
        for f in FL:
            r = inner_cv(f, kind, anchor); per[f] = r
        for K in (0, 3):
            ds, ts = [], []
            for f in FL:
                d, se = dmae(per[f][K], f, parent[f]); ds.append(d); ts.append(d/se if se else 0.0)
            LOG('   %s PC(K=%d) vs parent: d=(%+.5f,%+.5f,%+.5f) t=(%+.2f,%+.2f,%+.2f) pooled=%+.5f' % (
                tag, K, ds[0], ds[1], ds[2], ts[0], ts[1], ts[2], float(np.mean(ds))))
        ds0, ds3 = [], []
        for f in FL:
            d0 = np.abs(y_of(f)-per[f][0]) - np.abs(y_of(f)-anchor[f])
            d3 = np.abs(y_of(f)-per[f][3]) - np.abs(y_of(f)-anchor[f])
            ds0.append(float(d0.mean())); ds3.append(float(d3.mean()))
        LOG('   PC marginal on %s: K=0 -> (%+.5f,%+.5f,%+.5f) pooled %+.5f | K=3 -> (%+.5f,%+.5f,%+.5f) pooled %+.5f' % (
            tag, ds0[0], ds0[1], ds0[2], float(np.mean(ds0)), ds3[0], ds3[1], ds3[2], float(np.mean(ds3))))
        LOG('   iteration marginal (K=3 minus K=0) = %+.5f s' % (float(np.mean(ds3)) - float(np.mean(ds0))))
LOG('stack test done')
