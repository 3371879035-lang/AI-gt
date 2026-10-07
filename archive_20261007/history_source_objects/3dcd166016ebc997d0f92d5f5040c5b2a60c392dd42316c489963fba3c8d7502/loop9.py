"""loop9: STRUCTURE-variant search (input_features subsets / interaction kinds / backbone / multi-task),
evaluated in the verified fold protocol as blend25 = 0.75*M17 + 0.25*variant. Builds a ticket with the
current best formulation (base = 0.5*M17+0.5*variant, w=0.25, a=0.05, iron champion) when it improves
the best blend by >=2e-3 s. Never submits. Deadline 2026-10-04 10:00."""
import os, sys, json, time, importlib.util, hashlib, zipfile, shutil
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
Z = Path("Z:/"); CODE = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"; OUT = Z/"research/newpool6"; POOL = OUT/"pool"; POOL.mkdir(parents=True, exist_ok=True)
TICK = Path(r"D:\AI+钢铁1\DELIVER_22\nb7_struct"); TICK.mkdir(parents=True, exist_ok=True)
LOGF = Z/"logs/loop9.out.txt"; INBOX = Z/"INBOX_FOR_ASSISTANT.md"
DEADLINE = time.mktime(time.strptime("2026-10-04 10:00:00", "%Y-%m-%d %H:%M:%S"))
def say(m):
    s = "[%s] %s" % (time.strftime("%m-%d %H:%M"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s + chr(10))
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load("dist9", CODE/"distribution.py"); core = load("dio9", CODE/"data_io.py")
BASE = json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
tr = core.read_train(DATA); te = core.read_test(DATA)
x = tr[core.ALL_FEATURES].to_numpy(float); y = tr[["tap_iron","tap_time_len"]].to_numpy(float)
xe = te[core.ALL_FEATURES].to_numpy(float)
FOLDS = {}
for f, src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")):
    FOLDS[f] = np.asarray(json.loads((Z/"repro_repo"/src).read_text(encoding="utf-8"))["fold"]["valid"])
sys.path.insert(0, r"Z:\driver"); import newbase_eval as NE, build_newbase as B
NEWM6 = NE.NEWM6; yb = NE.yb
P0 = BASE["input_features"]; PAIRS = [tuple(v) for v in BASE["pair_names"]]
ALLF = list(core.ALL_FEATURES)
def variant(name):
    if name == "if_all":      return {"input_features": ALLF, "pair_names": [list(p) for p in PAIRS]}
    if name == "if_all_p2":   return {"input_features": ALLF, "pair_names": [list(p) for p in PAIRS[:2]]}
    if name == "kind_biv":    return {"interaction_kind": "bivariate"}
    if name == "kind_attn":   return {"interaction_kind": "pair_attention"}
    if name == "bb_mlp":      return {"backbone": "mlp", "interaction_kind": "product", "input_features": None, "pair_names": None}
    if name == "mode_aux":    return {"mode": "auxiliary_quantiles", "aux_weight": 0.4}
    if name == "scope_both":  return {"target_scope": "both"}
    if name == "pairs3b":     return {"pair_names": [["total_press_diff","hot_air_temp"],["coal_rate","coke_rate"],["air_volume","oxygen"]]}
    raise KeyError(name)
VARIANTS = ["if_all","if_all_p2","kind_biv","kind_attn","bb_mlp","mode_aux","scope_both","pairs3b"]
def train_fold(name, cfg, seed, f):
    out = POOL/("%s__%d__%s.npz" % (name, seed, f))
    if out.exists(): return out
    va = FOLDS[f]; mask = np.ones(len(x), bool); mask[va] = False
    pred, meta = D.fit_predict(cfg, x[mask], y[mask], x[va], seed=seed, feature_names=core.ALL_FEATURES)
    np.savez_compressed(out, time=np.asarray(pred[:, 1], float), epochs=np.array(meta["selected_epochs"]))
    return out
def build_ticket(name, base_deploy_time):
    w,a = 0.25,0.05
    P = w*B.mdv2+(1-w)*base_deploy_time
    raw = (1-a)*P+a*B.poolmean
    T = raw-(raw.mean()-B.t2_time.mean())
    import io
    s=io.StringIO(); s.write("sample_id,pred_tap_iron,pred_tap_time_len"+chr(10))
    for sid,ir,tt in zip(B.ids,B.iron,T): s.write("%s,%.10f,%.10f%s"%(sid,ir,tt,chr(10)))
    inner=s.getvalue().encode(); o=Z/"research"/("ticket_%s.csv"%name); o.write_bytes(inner)
    zp=Z/("求放过_%s_bf_tap_predict_round2.zip"%name)
    with zipfile.ZipFile(zp,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(o,"result.csv")
    ok=B.qa(T,name,zp.read_bytes(),inner)
    if ok: shutil.copy2(zp,TICK/zp.name)
    return ok, hashlib.sha256(zp.read_bytes()).hexdigest()[:16], hashlib.sha256(inner).hexdigest()[:16]
if __name__ == "__main__":
    say("loop9 start (structure variants; best blend25 %.4f)" % 4.6562)
    BEST = 4.6562; seed0 = 310000
    for it, name in enumerate(VARIANTS, 1):
        if time.time() > DEADLINE: break
        cfg = dict(BASE); cfg.update(variant(name)); seed = seed0 + it
        try:
            rows = {}
            for f in ("dev0","dev1","dev2"): train_fold(name, cfg, seed, f)
            for f in ("dev0","dev1","dev2"):
                with np.load(POOL/("%s__%d__%s.npz" % (name, seed, f))) as z: rows[f] = z["time"]
            v = NE.fa(rows); m = np.abs(yb-v).mean(); b25 = np.abs(yb-(0.75*NEWM6+0.25*v)).mean()
            hit = ""
            if b25 < BEST - 2e-3:
                BEST = b25
                pred, meta = D.fit_predict(cfg, x, y, xe, seed=seed, feature_names=core.ALL_FEATURES)
                np.savez_compressed(OUT/("pred_%s_full.npz" % name), pred=pred, selected_epochs=np.array(meta["selected_epochs"]))
                avail = sorted(int(Path(p).stem.split("_")[1]) for p in (Z/"research/newpool2").glob("pred_*_full.npz"))
                m17 = np.mean(np.stack([B.fullpred(s) for s in avail]), 0)
                base_dep = 0.5*m17+0.5*np.asarray(pred[:, 1], float)
                ok, zh, ih = build_ticket("nb7_%s" % name, base_dep)
                hit = " | TICKET %s zip %s inner %s ok %s" % (name, zh, ih, ok)
            say("it%d %-10s blend25 %.4f (best %.4f) mae %.4f%s" % (it, name, b25, BEST, m, hit))
        except Exception as e:
            say("it%d %-10s FAILED: %s" % (it, name, str(e)[:120]))
    say("loop9 done")