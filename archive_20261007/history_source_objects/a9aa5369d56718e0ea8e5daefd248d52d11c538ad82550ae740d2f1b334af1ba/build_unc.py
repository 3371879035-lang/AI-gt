import sys, hashlib, zipfile, io, shutil, json
import numpy as np
from pathlib import Path
Z = Path("Z:/"); OUT = Path(r"D:\AI+钢铁1\DELIVER_22\unc_greedy"); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, r"Z:\driver")
import build_newbase as B
d = np.load(Z/"research/stack3_weights.npz", allow_pickle=True); names = [str(x) for x in d["names"]]
# reload the unconstrained weights (saved by the previous run? no - recompute quickly via npz if saved)
p = Z/"research/unc_weights.npz"
if not p.exists(): print("MISSING unc weights - rerun optimizer"); sys.exit(1)
d = np.load(p, allow_pickle=True); w = d["w"]; names = [str(x) for x in d["names"]]
kit = json.loads((Z/"research/lineUnion/T5_union29_kit/model/members.json").read_text(encoding="utf-8"))
def deploy(name):
    if name.startswith("m00"):
        with np.load(Z/"research/newpool4"/("pred_%s_full.npz" % name)) as z: return np.asarray(z["pred"][:,1],float)
    if name.startswith("c8_"):
        with np.load(Z/"research/cfgpool"/("pred_c8_%d_full.npz" % int(name.split("_")[1]))) as z: return np.asarray(z["pred"][:,1],float)
    if name[0]=="d" and name[1:].isdigit():
        with np.load(Z/"research/newpool2"/("pred_%s_full.npz" % name[1:])) as z: return np.asarray(z["pred"][:,1],float)
    if name[0]=="t" and name[1:].isdigit():
        with np.load(Z/"research/rndpool"/("pred_t%04d_full.npz" % int(name[1:]))) as z: return np.asarray(z["pred"][:,1],float)
    if name[0]=="r" and name[1:].isdigit():
        with np.load(Z/"research/rndpool"/("pred_r%04d_full.npz" % int(name[1:]))) as z: return np.asarray(z["pred"][:,1],float)
    if name=="v_ep500":
        with np.load(Z/"research/newpool3"/"pred_v_ep500_full.npz") as z: return np.asarray(z["pred"][:,1],float)
    if name.startswith("v18_"):
        i=int(name.split("_")[1])
        if i==1:
            v=np.genfromtxt(r"Z:\research\v20y_retrain\pred_new\result.csv",delimiter=",",dtype=None,encoding="utf-8",names=True)
            return np.array([float(x) for x in v["pred_tap_time_len"]])
        with np.load(Z/"research/v20ypool"/("v%d_full.npz" % i)) as z: return np.asarray(z["e"][:,1],float)
    if name.startswith("kit_"):
        with np.load(Z/"research/lineUnion/T5_union29_kit/model/experts"/kit[int(name.split("_")[1])]["npz"]) as z: return np.asarray(z["pred"][:,1],float)
    return None
base = np.zeros(322); tot = 0.0; used = 0
for n, wi in zip(names, w):
    if abs(wi) <= 1e-4: continue
    q = deploy(n)
    if q is None: print("skip", n); continue
    base += wi*q; tot += wi; used += 1
print("deployed %d models, sum(w) %.4f" % (used, tot))
z = np.load(Z/"research/v20y_retrain/deploy_parents.npz"); e0=z["e"][:,0]; a0=z["a"][:,0]
irons = {"champ": B.iron, "k175": e0 + 1.75*(a0-e0)}
def csv(T, iron):
    s = io.StringIO(); s.write("sample_id,pred_tap_iron,pred_tap_time_len"+chr(10))
    for sid, ir, tt in zip(B.ids, iron, T): s.write("%s,%.10f,%.10f%s" % (sid, ir, tt, chr(10)))
    return s.getvalue().encode("utf-8")
for lam in (1.0, 1.25):
    T = B.t2_time + lam*(base - B.t2_time); T = T - (T.mean() - B.t2_time.mean())
    for ik in ("k175","champ"):
        tag = "unc_s%03d_%s" % (int(lam*100), ik)
        inner = csv(T, irons[ik]); o = Z/"research"/("ticket_%s.csv" % tag); o.write_bytes(inner)
        zp = Z/("求放过_%s_bf_tap_predict_round2.zip" % tag)
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(o, "result.csv")
        zb = zp.read_bytes(); inn = zipfile.ZipFile(io.BytesIO(zb)).read("result.csv")
        dd = np.genfromtxt(io.BytesIO(inn), delimiter=",", dtype=None, encoding="utf-8", names=True)
        ids=[str(x) for x in dd["sample_id"]]; ir=np.array([float(x) for x in dd["pred_tap_iron"]]); tt=np.array([float(x) for x in dd["pred_tap_time_len"]])
        ok = len(ids)==322 and ids==B.ids and abs(tt.mean()-B.t2_time.mean())<1e-9
        print("%-16s QA %s mean|d| %.4f zip %s inner %s" % (tag, ok, np.abs(tt-B.t2_time).mean(), hashlib.sha256(zb).hexdigest()[:16], hashlib.sha256(inn).hexdigest()[:16]))
        if ok: shutil.copy2(zp, OUT/zp.name)
print("done")