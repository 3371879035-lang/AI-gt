"""PC + ATTENTION member (the combination asked for): hierarchical latent states refined by iterating on
attention-weighted input-group prediction errors; trained end-to-end on the final TIME loss (gradient through
the iteration). Evaluated on the 3 dev folds against the six-seed parent."""
import os, sys, json, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of, REPO
Z = Path("Z:/"); LOGF = Z/"logs"/"pc_attention.out.txt"
def say(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m); print(s, flush=True)
    with LOGF.open('a', encoding='utf-8') as fh: fh.write(s+'\n')
X, names, Y, parent_t, cover, folds, n = load_all()   # X = 21 features (no spout_no)
y = Y[:, 1]
COVER = np.isfinite(parent_t)
FL = ("dev0","dev1","dev2")
B6 = [("base", s) for s in (260927,260928,260931,260932,260933,260934)]
PAR = {f: np.stack([t_of(t, s, f) for t, s in B6]).mean(0) for f in FL}
GROUPS = [["air_volume","cold_air_press","hot_air_press","oxygen","hot_air_temp","humidity","gas_rate"],
          ["furnace_top_press","upper_press_diff","lower_press_diff","total_press_diff","air_press_ratio"],
          ["furnace_top_temp_avg","air_speed","furnace_throat_temp","pig"],
          ["coal_rate","all_quality","consumption","fuel_rate","coke_rate"]]
idx = {nm: i for i, nm in enumerate(names)}
H = int(sys.argv[4]) if len(sys.argv) > 4 else 24
class PCAtt(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 48), nn.GELU(), nn.Linear(48, H), nn.Tanh())
        self.dec = nn.Linear(H, d)                      # reconstruct inputs from state
        self.err_att = nn.Sequential(nn.Linear(4*2, 8), nn.GELU(), nn.Linear(8, 4))   # attention over groups
        self.step = nn.GRUCell(12, H)
        self.head = nn.Sequential(nn.Linear(H + d, 24), nn.GELU(), nn.Linear(24, 1))
    def group_errors(self, x, xhat):
        e = []
        for g in GROUPS:
            c = [idx[nm] for nm in g if nm in idx]
            e.append((x[:, c] - xhat[:, c]).pow(2).mean(1))
        return torch.stack(e, 1)                        # (B,4)
    def refine(self, x, K=3):
        h = self.enc(x)
        for _ in range(K):
            xhat = self.dec(h)
            ge = self.group_errors(x, xhat)
            w = torch.softmax(self.err_att(torch.cat([ge, ge.detach()], 1)), 1)
            feats = torch.cat([w*ge, ge, w], 1)
            h = self.step(feats, h)
        return h, self.dec(h)
    def forward(self, x, t0, K=3):
        h, xhat = self.refine(x, K)
        r = self.head(torch.cat([h, x], 1)).squeeze(1)
        return t0*torch.exp(torch.clamp(r, -0.5, 0.5)), h, xhat
def folds_run(K, lam_rec, epochs=250, seed=262500):
    out = []
    for f in FL:
        tr = np.asarray(folds[f]['train']); va = np.asarray(folds[f]['valid'])
        tr = tr[COVER[tr]]; va = va[COVER[va]]
        mu, sd = X[tr].mean(0), X[tr].std(0)+1e-9
        xt = torch.tensor((X[tr]-mu)/sd, dtype=torch.float32); xv = torch.tensor((X[va]-mu)/sd, dtype=torch.float32)
        ym = y[tr].mean()
        yt = torch.tensor(y[tr]/ym, dtype=torch.float32); t0t = torch.tensor(parent_t[tr]/ym, dtype=torch.float32)
        t0v = torch.tensor(parent_t[va], dtype=torch.float32)
        torch.manual_seed(seed); m = PCAtt(X.shape[1])
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
        for ep in range(epochs):
            m.train(); opt.zero_grad()
            pred, h, xhat = m(xt, t0t, K)
            loss = (pred - yt).abs().mean() + lam_rec*((xt - xhat)**2).mean()
            loss.backward(); opt.step()
        m.eval()
        with torch.enable_grad():
            p, h, xhat = m(xv, t0v, K)
        pred = p.detach().numpy()  # already in raw seconds (t0 was raw)
        d = np.abs(y[va]-pred) - np.abs(y[va]-parent_t[va])
        out.append(float(d.mean()))
    return out
if __name__ == '__main__':
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    lam = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 262500
    H = int(sys.argv[4]) if len(sys.argv) > 4 else 24
    say('PC+ATTENTION start K=%d lam=%.2f seed=%d H=%d' % (K, lam, seed, H))
    ds = folds_run(K, lam, seed=seed)
    say('K=%d lam=%.2f seed=%d H=%d  per-fold %s  pooled %+.5f s  helps %d/3' % (K, lam, seed, H, ['%+.4f' % x for x in ds], float(np.mean(ds)), sum(1 for x in ds if x < 0)))
    say('PC+ATTENTION done')
