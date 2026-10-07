"""PC diagnostic: does the state iteration actually reduce the internal energy, and does that reduction
travel to the outer Time error? Same 4-arm trained models as linePC; logs E_k for k=0..3 on held-out rows.
No true Time enters the iteration; labels are used only for training and scoring."""
import os, json, math, time, csv
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np, torch, torch.nn as nn
Z = Path('Z:/'); REPO = Z/'repro_repo'; ROOT = Z/'research'/'linePC'; ROOT.mkdir(parents=True, exist_ok=True)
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
NAMES = (REPO/'work/v20y_final_20260926/data/train_features.csv').read_text(encoding='utf-8').splitlines()[0].split(',')[1:]
FEAT = np.genfromtxt(REPO/'work/v20y_final_20260926/data/train_features.csv', delimiter=',', dtype=float, skip_header=1)[:, 1:]
rec = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
X = FEAT[:, [NAMES.index(n) for n in rec['input_features'] if n in NAMES]]
B6 = [('base', s) for s in (260927,260928,260931,260932,260933,260934)]
FL = ('dev0','dev1','dev2')
def LOG(m):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), m), flush=True)
    (ROOT/'linePC_diag.jsonl').open('a', encoding='utf-8').write(json.dumps({'t': time.strftime('%F %T'), 'msg': m}, ensure_ascii=False)+'\n')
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
    def infer_traj(self, x, lr=0.2, K=3):
        z1_0, z2_0 = self.states(x)
        out = [float(self.err(x, z1_0, z2_0))]
        z1 = z1_0.detach().clone().requires_grad_(True); z2 = z2_0.detach().clone().requires_grad_(True)
        for _ in range(K):
            e = self.err(x, z1, z2)
            g1_, g2_ = torch.autograd.grad(e, (z1, z2))
            z1 = (z1 - lr*g1_).detach().requires_grad_(True); z2 = (z2 - lr*g2_).detach().requires_grad_(True)
            out.append(float(self.err(x, z1, z2)))
        return out, z1, z2, z1_0, z2_0
    def out(self, x, t0, z1, z2):
        r = self.head(torch.cat([z1, z2, x], 1)).squeeze(1)
        return t0*torch.exp(torch.clamp(r, -0.5, 0.5))
rows_all = []
for fold in FL:
    rows = np.asarray(FOLDS[fold]['valid']); y = Y[rows][:, 1]
    t0 = np.stack([time_of(t, s, fold) for t, s in B6]).mean(0)
    rng = np.random.RandomState(717); chunks = np.array_split(rng.permutation(len(rows)), 4)
    E = np.zeros((len(rows), 4)); P0 = np.zeros(len(rows)); P3 = np.zeros(len(rows)); MOVE1 = np.zeros(len(rows)); MOVE2 = np.zeros(len(rows))
    for i in range(4):
        te = chunks[i]; tr = np.concatenate([chunks[j] for j in range(4) if j != i])
        mu, sd = X[rows[tr]].mean(0), X[rows[tr]].std(0)+1e-9
        xt = torch.tensor((X[rows[tr]]-mu)/sd, dtype=torch.float32); xe = torch.tensor((X[rows[te]]-mu)/sd, dtype=torch.float32)
        ym = y[tr].mean()
        yt = torch.tensor(y[tr]/ym, dtype=torch.float32); t0t = torch.tensor(t0[tr]/ym, dtype=torch.float32); t0e = torch.tensor(t0[te], dtype=torch.float32)
        torch.manual_seed(260927 + i)
        m = Hier(X.shape[1]); opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
        for ep in range(200):
            m.train(); opt.zero_grad()
            # training forward uses the same 3-step inference
            traj, z1k, z2k, _, _ = m.infer_traj(xt)
            pred = m.out(xt, t0t, z1k, z2k)
            loss = (pred - yt).abs().mean() + 0.1*m.err(xt, z1k, z2k)
            loss.backward(); opt.step()
        m.eval()
        with torch.enable_grad():
            traj, z1k, z2k, z10, z20 = m.infer_traj(xe)
            z1_0, z2_0 = m.states(xe)
            p0 = m.out(xe, t0e, z1_0, z2_0)
            p3 = m.out(xe, t0e, z1k, z2k)
        for k in range(4): E[te, k] = np.atleast_1d(np.asarray(traj[k] if k == 0 else 0))[0] if False else 0
        # per-row energies require per-row forward; recompute per row (cheap: 172 rows)
        for j, idx in enumerate(te):
            xj = xe[j:j+1]
            with torch.enable_grad():
                traj_j, z1j, z2j, a1, a2 = m.infer_traj(xj)
                pp0 = m.out(xj, t0e[j:j+1], a1, a2); pp3 = m.out(xj, t0e[j:j+1], z1j, z2j)
            E[idx, :] = traj_j
            P0[idx] = float(pp0); P3[idx] = float(pp3)
            MOVE1[idx] = float((z1j - a1).abs().mean()); MOVE2[idx] = float((z2j - a2).abs().mean())
    e0, e3 = E[:, 0], E[:, 3]
    dE = e3 - e0; derr = np.abs(y - P3) - np.abs(y - P0)
    frac = float((dE < 0).mean())
    LOG('%s E0=%.5f E1=%.5f E2=%.5f E3=%.5f | frac(E3<E0)=%.3f | mean_dE=%+.5f | move(z1)=%.4f move(z2)=%.4f' % (
        fold, E[:,0].mean(), E[:,1].mean(), E[:,2].mean(), E[:,3].mean(), frac, float(dE.mean()), float(MOVE1.mean()), float(MOVE2.mean())))
    LOG('   outer Time: MAE(K=0)=%.4f MAE(K=3)=%.4f | corr(dE, d|err|)=%+.3f | quartiles of dE: best-quartile d|err|=%+.4f worst=%+.4f' % (
        float(np.abs(y-P0).mean()), float(np.abs(y-P3).mean()), float(np.corrcoef(dE, derr)[0,1]),
        float(derr[np.argsort(dE)[:len(dE)//4]].mean()), float(derr[np.argsort(dE)[-len(dE)//4:]].mean())))
    rows_all.append({'fold': fold, 'E': E.tolist(), 'y': y.tolist(), 'P0': P0.tolist(), 'P3': P3.tolist(), 'dE': dE.tolist()})
json.dump(rows_all, (ROOT/'linePC_diag_rows.json').open('w', encoding='utf-8'))
alls = np.concatenate([np.array(r['dE']) for r in rows_all])
LOG('POOLED: mean_dE=%+.5f frac(E3<E0)=%.3f  (negative dE = energy actually decreased)' % (float(alls.mean()), float((alls<0).mean())))
LOG('PC diagnostic done')
