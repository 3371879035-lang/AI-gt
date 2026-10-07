"""loop8: variant search around the retrained base. Each iteration trains ONE mutated recipe (3 fold models),
scores blend25 = 0.75*NEWM6 + 0.25*variant, and if it beats the best blend by >= 2e-3 s:
trains the full model and builds a ticket (base = 0.75*NEWM6_deploy + 0.25*variant_full, pool a=0.2).
Never submits. Deadline 2026-10-04 10:00."""
import os, sys, json, time, random, importlib.util, hashlib, zipfile
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
Z = Path("Z:/"); CODE = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
OUT = Z/"research/newpool4"; POOL = OUT/"pool"; POOL.mkdir(parents=True, exist_ok=True)
TICK = Path(r"D:\AI+钢铁1\DELIVER_22\nb3_loop8"); TICK.mkdir(parents=True, exist_ok=True)
LOGF = Z/"logs/loop8.out.txt"; INBOX = Z/"INBOX_FOR_ASSISTANT.md"
DEADLINE = time.mktime(time.strptime("2026-10-04 10:00:00", "%Y-%m-%d %H:%M:%S"))
def say(m):
    s = "[%s] %s" % (time.strftime("%m-%d %H:%M"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s + chr(10))
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load("dist8", CODE/"distribution.py"); core = load("dio8", CODE/"data_io.py")
BASE = json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
tr = core.read_train(DATA); te = core.read_test(DATA)
x = tr[core.ALL_FEATURES].to_numpy(float); y = tr[["tap_iron","tap_time_len"]].to_numpy(float)
xe = te[core.ALL_FEATURES].to_numpy(float)
FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
sys.path.insert(0, r"Z:\driver"); import newbase_eval as NE
import build_newbase as B
NEWM6 = NE.NEWM6; yb = NE.yb
BEST = 4.6620  # ep500 blend25
KNOBS = {"width":[12,16,20,24,32], "depth":[2,3], "learning_rate":[0.0005,0.001,0.002], "weight_decay":[0.001,0.003,0.01],
         "aux_weight":[0.1,0.2,0.3,0.4], "batch_size":[128,256,512], "epochs":[300,500,700], "patience":[40,60]}
if __name__ == "__main__":
    rng = random.Random(20261003); it = 0
    say("loop8 start (best blend25 MAE %.4f)" % BEST)
    while time.time() < DEADLINE:
        it += 1; name = "m%04d" % it; seed = 280000 + it
        cfg = dict(BASE); knobs = rng.sample(sorted(KNOBS), 2)
        for k in knobs: cfg[k] = rng.choice(KNOBS[k])
        ok = True
        for f in ("dev0","dev1","dev2"):
            out = POOL/("%s__%d__%s.npz" % (name, seed, f))
            if out.exists(): continue
            va = FOLDS[f]; mask = np.ones(len(x), bool); mask[va] = False
            try:
                pred, meta = D.fit_predict(cfg, x[mask], y[mask], x[va], seed=seed, feature_names=core.ALL_FEATURES)
            except Exception as e:
                say("iter %d %s FAILED: %s" % (it, {k: cfg[k] for k in knobs}, str(e)[:80])); ok = False; break
            np.savez_compressed(out, time=np.asarray(pred[:, 1], float), epochs=np.array(meta["selected_epochs"]))
        if not ok: continue
        rows = {}
        for f in ("dev0","dev1","dev2"):
            with np.load(POOL/("%s__%d__%s.npz" % (name, seed, f))) as z: rows[f] = z["time"]
        v = NE.fa(rows); m = np.abs(yb-v).mean(); b25 = np.abs(yb-(0.75*NEWM6+0.25*v)).mean()
        hit = ""
        if b25 < BEST - 2e-3:
            BEST = b25
            pred, meta = D.fit_predict(cfg, x, y, xe, seed=seed, feature_names=core.ALL_FEATURES)
            np.savez_compressed(OUT/("pred_%s_full.npz" % name), pred=pred, selected_epochs=np.array(meta["selected_epochs"]))
            base_deploy = 0.75*B.col(mem=[m2 for m2 in B.mem if False]) if False else None
            avail = sorted(int(Path(p).stem.split("_")[1]) for p in (Z/"research/newpool2").glob("pred_*_full.npz"))
            newm6_deploy = np.mean(np.stack([B.fullpred(s) for s in avail]), 0)
            with np.load(OUT/("pred_%s_full.npz" % name)) as z: vf = np.asarray(z["pred"][:, 1], float)
            base = 0.75*newm6_deploy + 0.25*vf
            P = 0.5*B.mdv2 + 0.5*base
            raw = 0.8*P + 0.2*B.poolmean
            T = raw - (raw.mean() - B.t2_time.mean())
            inner = B.csv_bytes(T); csvp = Z/"research"/("ticket_%s.csv" % name); csvp.write_bytes(inner)
            zp = Z/("求放过_nb3_%s_bf_tap_predict_round2.zip" % name)
            with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(csvp, "result.csv")
            qa = B.qa(T, "nb3_%s" % name, zp.read_bytes(), inner)
            if qa:
                import shutil; shutil.copy2(zp, TICK/zp.name)
                hit = " | TICKET %s blend25 %.4f zip %s inner %s cfg %s" % (zp.name, b25, hashlib.sha256(zp.read_bytes()).hexdigest()[:12], hashlib.sha256(inner).hexdigest()[:12], {k: cfg[k] for k in knobs})
        say("it%d %s blend25 %.4f (best %.4f) mae %.4f%s" % (it, {k: cfg[k] for k in knobs}, b25, BEST, m, hit))
        if it % 3 == 0:
            with INBOX.open("a", encoding="utf-8") as fh: fh.write("[%s] LOOP8 it%d best blend25 %.4f%s\n" % (time.strftime("%m-%d %H:%M"), it, BEST, hit))
    say("loop8 done")