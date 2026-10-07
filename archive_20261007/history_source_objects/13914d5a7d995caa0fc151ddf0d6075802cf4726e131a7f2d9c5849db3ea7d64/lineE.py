
"""Line E: does adding PLAIN-config seeds keep helping? (the mechanism behind every past gain)
LOCAL-ONLY: paired dev-fold MAE (s) vs the 6-seed parent."""
import os, json, math, time, csv
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import importlib.util, sys, ast
Z = Path("Z:/"); REPO = Z/"repro_repo"; ROOT = Z/"research"/"lineE"; ROOT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO/"work/v20y_final_20260926")); import core
tr = core.read_train(REPO/"work/v20y_final_20260926/data")
NAMES = list(core.ALL_FEATURES)
X = tr[NAMES].to_numpy(float); Y = tr[["tap_iron","tap_time_len"]].to_numpy(float)
BASE = json.loads((REPO/"work/structural_dream_20260927_r03_submission/CANDIDATES.json").read_text(encoding="utf-8"))[0]["recipe"]
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
DD = load("dist", REPO/"work/structural_dream_20260927_r03_confirm/distribution.py")
FOLDS = {}
for fold, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                  ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                  ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[fold] = json.loads((REPO/src).read_text(encoding="utf-8"))["fold"]
def say(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)
    (ROOT/"lineE_history.jsonl").open("a", encoding="utf-8").write(json.dumps({"t": time.strftime("%F %T"), "msg": m}, ensure_ascii=False)+"\n")
say("LOCAL-ONLY: paired dev-fold MAE (s) vs the 6-seed local parent; official receipts never enter.")
NEW = [260961,260962,260963,260964,260965,260966]
def job(a):
    fold, seed = a; f = ROOT/f"{fold}_{seed}.npz"
    if f.exists():
        with np.load(f) as z: return a, z["time"]
    tr_i = np.asarray(FOLDS[fold]["train"]); va = np.asarray(FOLDS[fold]["valid"])
    with threadpool_limits(limits=1):
        pred, meta = DD.fit_predict(BASE, X[tr_i], Y[tr_i], X[va], seed=seed, feature_names=NAMES)
    np.savez_compressed(f, time=pred[:,1]); return a, pred[:,1]
jobs = [(f,s) for f in ("dev0","dev1","dev2") for s in NEW]
with ThreadPoolExecutor(max_workers=9) as ex: got = dict(ex.map(job, jobs))
say("new plain seeds fitted: %d" % len(got))
POOL = Z/"research"/"overnight_20260929_new"/"pool"
def base6(fold):
    A=[]
    for s in (260927,260928,260931,260932,260933,260934):
        q = POOL/f"base__{s}__{fold}.npz"
        if q.exists():
            with np.load(q) as z: A.append(z["time"])
    return np.stack(A) if len(A)==6 else None
for fold in ("dev0","dev1","dev2"):
    B = base6(fold)
    if B is None: say("missing parent cache %s" % fold); continue
    y = Y[FOLDS[fold]["valid"]][:,1]; ref = B.mean(0)
    for k in range(1, len(NEW)+1):
        pred = np.mean(np.vstack([B, np.stack([got[(fold,s)] for s in NEW[:k]])]), axis=0)
        d = np.abs(y-pred)-np.abs(y-ref); dd=float(d.mean()); se=float(d.std(ddof=1)/math.sqrt(len(d)))
        say("%s +%d plain seeds d=%+.5f t=%+.2f" % (fold, k, dd, dd/se if se>0 else 0))
say("LINE E done")
