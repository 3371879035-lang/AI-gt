"""Predictive-coding-inspired hybrid inference, 4-arm paired control on the three local folds.
Arms: parent (frozen local six-seed mean) | plain residual | hierarchical K=0 | same model K=3.
Test-time iteration uses ONLY input reconstruction + inter-layer errors (no true labels)."""
import os, json, math, time, csv
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np, torch, torch.nn as nn
Z = Path('Z:/'); REPO = Z/'repro_repo'
ROOT = Z/'research'/'linePC'; ROOT.mkdir(parents=True, exist_ok=True)
POOLS = [Z/'research'/'overnight_20260929_new'/'pool', Z/'research'/'a4'/'pool', Z/'research'/'a3'/'pool']
with (REPO/'work/v20y_final_20260926/data/train_samples.csv').open(encoding='utf-8-sig', newline='') as fh:
    rows = list(csv.DictReader(fh)); feat = np.genfromtxt(REPO/'work/v20y_final_20260926/data/train_features.csv', delimiter=',', dtype=None, encoding='utf-8', names=True)
Y = np.array([[float(r['tap_iron']), float(r['tap_time_len'])] for r in rows])
FR = REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json'
import sys; sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
X = np.genfromtxt(REPO/'work/v20y_final_20260926/data/train_features.csv', delimiter=',', dtype=float, skip_header=1)[:, 1:]
NAMES = [c for c in (REPO/'work/v20y_final_20260926/data/train_features.csv').read_text(encoding='utf-8').split(chr(10),1)[0].strip().split(',')][1:]
rec = json.loads(FR.read_text(encoding='utf-8'))[0]['recipe']
MISS = [n for n in rec['input_features'] if n not in NAMES]; print('features not in CSV (dropped):', MISS, flush=True); IDX = [NAMES.index(n) for n in rec['input_features'] if n in NAMES]
X = X[:, IDX]
FOLDS = {}
for fold, src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
                  ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
                  ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[fold] = json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
def parent_time(fold):
    A = []
    for s in (260927,260928,260931,260932,260933,260934):
        for p in POOLS:
            q = p/f'base__{s}__{fold}.npz'
            if q.exists():
                with np.load(q) as z: A.append(z['time']); break
    return np.mean(A, axis=0) if len(A) == 6 else None
def say(m):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), m), flush=True)
    (ROOT/'linePC_history.jsonl').open('a', encoding='utf-8').write(json.dumps({'t': time.strftime('%F %T'), 'msg': m}, ensure_ascii=False)+'\n')
say('LOCAL-ONLY: paired dev-fold MAE (s) vs the local six-seed parent; no labels used at test-time inference.')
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
        super().__init__(); self.net = nn.Sequential(nn.Linear(d,40), nn.GELU(), nn.Linear(40,24), nn.GELU(), nn.Linear(24,1))
    def forward(self, x, t0, K=0):
        return t0*torch.exp(torch.clamp(self.net(x).squeeze(1), -0.5, 0.5)), None, None
def inner_cv(fold, kind, seed=260927, epochs=200, nsplit=4, rng_seed=717):
    va = np.asarray(FOLDS[fold]['valid']); y = Y[va][:,1]; t0 = parent_time(fold)
    rng = np.random.RandomState(rng_seed); order = rng.permutation(len(va)); chunks = np.array_split(order, nsplit)
    out = {K: np.zeros(len(va)) for K in (0,3)}; cover = np.zeros(len(va), bool)
    for i in range(nsplit):
        te = chunks[i]; tr = np.concatenate([chunks[j] for j in range(nsplit) if j != i])
        mu, sd = X[va[tr]].mean(0), X[va[tr]].std(0)+1e-9
        xt = torch.tensor((X[va[tr]]-mu)/sd, dtype=torch.float32); xe = torch.tensor((X[va[te]]-mu)/sd, dtype=torch.float32)
        yt = torch.tensor(y[tr]/y[tr].mean(), dtype=torch.float32)
        t0t = torch.tensor(t0[tr]/y[tr].mean(), dtype=torch.float32); t0e = torch.tensor(t0[te], dtype=torch.float32)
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
        for K in (0,3):
            with torch.enable_grad():
                p, _, _ = m(xe, t0e, K)
            out[K][te] = p.detach().numpy()  # t0e already in raw seconds; ratio output
        cover[te] = True
    assert cover.all()
    return out
HIST = Z/'research'/'linePC'/'inner_results.jsonl'
def say(m):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), m), flush=True)
    (Z/'research'/'linePC'/'linePC_history.jsonl').open('a', encoding='utf-8').write(json.dumps({'t': time.strftime('%F %T'), 'msg': m}, ensure_ascii=False)+'\n')
say('DESIGN: 4-fold inner CV strictly inside each dev fold valid set -> every row scored out-of-sample; anchor = frozen local six-seed parent time (available for all rows).')
rows = []
for fold in ('dev0','dev1','dev2'):
    va = np.asarray(FOLDS[fold]['valid']); y = Y[va][:,1]; ref = parent_time(fold)
    base_mae = float(np.abs(y-ref).mean())
    say('%s parent six-seed MAE = %.4f s (n=%d)' % (fold, base_mae, len(y)))
    store = {}
    for kind in ('plain','hier'):
        t = time.time(); store[kind] = inner_cv(fold, kind); say('%s %s inner-CV %.0fs' % (fold, kind, time.time()-t))
    line = {'fold': fold, 'n': int(len(y)), 'parent_mae': base_mae}
    for tag, key in (('plain', ('plain',0)), ('hier_K0', ('hier',0)), ('hier_K3', ('hier',3))):
        p = store[key[0]][key[1]]; d = np.abs(y-p)-np.abs(y-ref)
        tstat = float(d.mean()/(d.std(ddof=1)/math.sqrt(len(d))))
        line[tag] = {'mae': float(np.abs(y-p).mean()), 'delta': float(d.mean()), 't': tstat}
        say('   %-8s MAE=%.4f  delta=%+.4f s  t=%+.2f' % (tag, line[tag]['mae'], line[tag]['delta'], tstat))
    rows.append(line)
    HIST.open('a', encoding='utf-8').write(json.dumps(line, ensure_ascii=False)+'\n')
say('ARM SUMMARY (mean over 3 folds):')
for tag in ('plain','hier_K0','hier_K3'):
    ds = np.array([r[tag]['delta'] for r in rows]); ts = np.array([r[tag]['t'] for r in rows])
    say('   %-8s pooled delta=%+.4f s  worst fold=%+.4f  all-negative=%s' % (tag, ds.mean(), ds.max(), bool((ds < 0).all())))
say('LINE PC done: K=0 vs K=3 is the SAME trained weights -> pure inference-time iteration ablation.')