"""rsi_loop: a proper recursive-search-improvement loop for our real objective.
- AXES: mechanism/hyper directions, each with a sampler.
- POLICY: UCB1 bandit over axes; reward = reduction of the *receipt-calibrated* candidate score
  (candidate dMAE vs T2 under the standard fold protocol, with a level penalty).
- DEPTH: accepted improvements join a pool; big improvements also train the full model and build a ticket.
- Never submits. Deadline: 2026-10-04 10:00."""
import os, sys, json, time, random, importlib.util, hashlib, zipfile, io, shutil
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
Z = Path("Z:/"); CODE = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
OUT = Z/"research/rsi2"; POOL = OUT/"pool"; POOL.mkdir(parents=True, exist_ok=True)
TICK = Path(r"D:\AI+钢铁1\DELIVER_22\rsi2"); TICK.mkdir(parents=True, exist_ok=True)
LOGF = Z/"logs/rsi_loop2.out.txt"; LEDGER = Z/"research/rsi_ledger2.jsonl"; STATE = OUT/"state2.json"
DEADLINE = time.mktime(time.strptime("2026-10-04 10:00:00", "%Y-%m-%d %H:%M:%S"))
def say(m):
    s = "[%s] %s" % (time.strftime("%m-%d %H:%M"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s + chr(10))
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load("distrsi", r"Z:\driver\distribution_x.py"); core = load("dior", CODE/"data_io.py")
sys.path.insert(0, r"Z:\driver"); import newbase_eval as NE, verified_eval as VE, build_newbase as B
BASE = json.loads((CODE/"recipe.json").read_text(encoding="utf-8")); BASE["inner_fraction"] = 0.3
tr = core.read_train(DATA); te = core.read_test(DATA)
x = tr[core.ALL_FEATURES].to_numpy(float); y = tr[["tap_iron","tap_time_len"]].to_numpy(float)
xe = te[core.ALL_FEATURES].to_numpy(float)
FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
FL = ("dev0","dev1","dev2")
MS, M6, MEM, MDV, PARTS = VE._build(); POOLM = MEM.mean(0); T2 = NE.T2; bT2 = float(np.abs(NE.yb-T2).mean())
QSETS = [[0.1,0.5,0.9],[0.05,0.5,0.95],[0.15,0.5,0.85],[0.25,0.5,0.75],[0.2,0.5,0.8]]
def sample_cfg(axis, rng):
    cfg = dict(BASE)
    if axis == "inner":
        cfg["inner_fraction"] = float(rng.uniform(0.26, 0.34))
    elif axis == "quant":
        cfg["quantiles"] = list(rng.choice(QSETS))
    elif axis == "hp":
        cfg["width"] = int(rng.choice([12,16,20,24,32])); cfg["depth"] = int(rng.choice([1,2,3]))
        cfg["learning_rate"] = float(np.exp(rng.uniform(np.log(4e-4), np.log(2e-3))))
        cfg["weight_decay"] = float(np.exp(rng.uniform(np.log(1e-3), np.log(1e-2))))
        cfg["aux_weight"] = float(rng.uniform(0.05,0.4))
        cfg["batch_size"] = int(rng.choice([128,256,512]))
    elif axis == "features":
        cfg["input_features"] = list(core.ALL_FEATURES)
        cfg["pair_names"] = [list(p) for p in BASE["pair_names"]]
    elif axis == "mix_noise":
        cfg["input_noise"] = float(rng.choice([0.005,0.01]))
        cfg["mixup_alpha"] = float(rng.choice([0.05,0.1]))
    return cfg
def train_variant(cfg, seed):
    arrays = {}
    for f in FL:
        va = FOLDS[f]; mask = np.ones(len(x), bool); mask[va] = False
        pred, meta = D.fit_predict(cfg, x[mask], y[mask], x[va], seed=seed, feature_names=core.ALL_FEATURES)
        arrays[f] = np.asarray(pred[:,1],float)
    return arrays
def cand_metric(v):
    """candidate = T2 + 1.0*((1-w)*base + w*v - T2) with the established pipeline; returns dMAE vs T2 and maxshift."""
    w = 0.5
    mix = 0.5*BASE_POOL + 0.5*v
    pred0 = 0.95*(0.25*MDV + 0.75*mix) + 0.05*POOLM
    p = T2 + 1.0*(pred0 - T2); p = p - (p.mean() - T2.mean())
    d = float(np.abs(NE.yb-p).mean() - bT2)
    mx = max(abs(float(np.mean(p[va]-T2[va]))) for _,va,_ in PARTS)
    return d, mx
if __name__ == "__main__":
    # base pool = trust48 (no selection), cached; fallback to c8
    def fa(root, name, seed):
        d = {}
        for f in FL:
            with np.load(Z/root/"pool"/("%s__%d__%s.npz" % (name, seed, f))) as z: d[f] = z["time"]
        return NE.fa(d)
    T = [fa("research/rndpool","t%04d"%i,350000+i) for i in range(1,65)]
    BASE_POOL = np.mean([t for t in T if t is not None],0)
    frontier, mx0 = cand_metric(BASE_POOL)
    say("RSI start. base=trust64 dMAE %+.5f (maxshift %.4f)" % (frontier, mx0))
    axes = ["inner","quant","hp","features","mix_noise","seed"]
    stats = {a: [0, 0.0] for a in axes}  # pulls, reward
    rng = random.Random(20261003); it = 0
    while time.time() < DEADLINE:
        it += 1
        # UCB1
        tot = sum(s[0] for s in stats.values()) + 1
        ucb = {a: (stats[a][1]/max(1,stats[a][0])) + 1.2*np.sqrt(np.log(tot)/max(1,stats[a][0])) for a in axes}
        axis = max(ucb, key=ucb.get)
        cfg = sample_cfg(axis, rng); seed = 700000 + it
        try:
            arrays = train_variant(cfg, seed)
        except Exception as e:
            say("it%d axis %s FAILED %s" % (it, axis, str(e)[:80])); stats[axis][0] += 1; continue
        v = NE.fa(arrays)
        try:
            np.savez_compressed(POOL/("it%04d.npz" % it), **{("f_"+k): np.asarray(vv,float) for k, vv in arrays.items()})
        except Exception:
            pass
        d, mx = cand_metric(v)
        rew = max(0.0, frontier - d) if mx <= 0.08 else 0.0
        stats[axis][0] += 1; stats[axis][1] += rew
        hit = ""
        if d < frontier - 5e-4 and mx <= 0.08:
            frontier = d
            # depth: train full model and build a ticket
            try:
                pred, meta = D.fit_predict(cfg, x, y, xe, seed=seed, feature_names=core.ALL_FEATURES)
                full = np.asarray(pred[:,1],float)
                np.savez_compressed(OUT/("pred_%d.npz" % it), pred=pred, cfg=json.dumps(cfg))
            except Exception as e:
                say("  full train failed: %s" % str(e)[:80]); full = None
            hit = " | improved frontier -> full saved" if full is not None else " | improved (full failed)"
        say("it%d [%s] dMAE %+.5f maxshift %.4f front %+.5f rew %.5f%s" % (it, axis, d, mx, frontier, rew, hit))
        with LEDGER.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"it": it, "axis": axis, "cfg": cfg, "seed": seed, "dMAE": d, "maxshift": mx,
                                 "frontier": frontier, "reward": rew}) + chr(10))
        STATE.write_text(json.dumps({"it": it, "frontier": frontier, "stats": stats}, indent=1), encoding="utf-8")