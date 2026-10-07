import json, hashlib, shutil, subprocess, sys
from pathlib import Path
import numpy as np
Z = Path("Z:/"); ROOT = Z/"research"/"t2_a06"; ROOT.mkdir(parents=True, exist_ok=True)
KIT = Z/"research"/"lineUnion"/"T5_union29_kit"; MODEL = KIT/"model"
mem = json.loads((MODEL/"members.json").read_text(encoding="utf-8"))
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; SUB = np.where(cover)[0]
sc = []
for m in mem:
    q = [t_of(m["tag"], m["seed"], f) for f in ("dev0","dev1","dev2")]
    pm = np.full(n, np.nan)
    for f, arr in zip(("dev0","dev1","dev2"), q):
        if arr is not None: pm[np.asarray(folds[f]["valid"])] = arr
    ok = np.isfinite(pm[SUB]).all()
    sc.append((float(np.abs(pm[SUB]-y[SUB]).mean()) if ok else 9e9, m))
sc.sort(key=lambda t: t[0]); pick = [m for _, m in sc[:12]]
with np.load(MODEL/"mdv2_time.npz") as z: mdv2 = z["base_time"].copy()
t2csv = Path(r"D:\AI+钢铁\T2_repro_kit\result.csv")
lines = t2csv.read_text(encoding="utf-8-sig").splitlines()
t2_time = np.array([float(l.split(",")[2]) for l in lines[1:]])
base6 = [m for m in mem if m["tag"] == "base"]
def preds(ms):
    out = []
    for m in ms:
        with np.load(MODEL/"experts"/m["npz"]) as z: out.append(z["pred"][:, 1])
    return np.array(out)
mean6 = preds(base6).mean(0)
pool12 = preds(pick).mean(0)
parent = 0.5*mdv2 + 0.5*mean6
raw = 0.4*parent + 0.6*pool12
T = raw - (raw.mean() - t2_time.mean())
ALPHA, K = 0.6, len(pick)
print("recipe: 0.4*T2 + 0.6*mean(top-%d members); level shift removed %+.4f s; mean|d| vs T2 %.4f s" % (K, raw.mean()-t2_time.mean(), np.mean(np.abs(T-t2_time))))
OUT = ROOT/"T2_A06_kit"; M2 = OUT/"model"
if OUT.exists(): shutil.rmtree(OUT)
(M2/"experts").mkdir(parents=True); (OUT/"code").mkdir(parents=True); (OUT/"evidence").mkdir(parents=True)
shutil.copy2(MODEL/"mdv2_time.npz", M2/"mdv2_time.npz"); shutil.copy2(MODEL/"champion_iron.csv", M2/"champion_iron.csv")
mm = []
for i, m in enumerate(pick + base6):
    name = "%02d_%s_%d.npz" % (i, m["tag"], m["seed"])
    with np.load(MODEL/"experts"/m["npz"]) as z: p = z["pred"].copy()
    np.savez_compressed(M2/"experts"/name, pred=p)
    mm.append({"index": i, "tag": m["tag"], "seed": m["seed"], "npz": name, "role": "pool12" if m in pick else "base6",
               "sha256": hashlib.sha256((M2/"experts"/name).read_bytes()).hexdigest()})
(M2/"members.json").write_text(json.dumps(mm, ensure_ascii=False, indent=1), encoding="utf-8")
(OUT/"code"/"assemble.py").write_text('''"""Assemble T2-A06: parent = 0.5*MDV2 + 0.5*mean(6 base seeds); T = 0.4*parent + 0.6*mean(12 pool members),
then level-neutralised to the frozen champion time. Iron byte-identical to champion."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; MODEL = HERE.parent/'model'
def assemble(out=None):
    members = json.loads((MODEL/'members.json').read_text(encoding='utf-8'))
    with np.load(MODEL/'mdv2_time.npz') as z: mdv2 = z['base_time'].copy()
    def mean_of(role):
        a = []
        for m in members:
            if m['role'] == role:
                with np.load(MODEL/'experts'/m['npz']) as z: a.append(z['pred'][:, 1])
        return np.mean(a, axis=0)
    parent = 0.5*mdv2 + 0.5*mean_of('base6')
    raw = 0.4*parent + 0.6*mean_of('pool12')
    ref = HERE.parent/'evidence'/'reference_t2_time.npy'
    t2 = np.load(ref)
    raw = raw - (raw.mean() - t2.mean())
    rows = np.genfromtxt(MODEL/'champion_iron.csv', delimiter=',', dtype=None, encoding='utf-8', names=True)
    iron = np.array([float(x) for x in rows['pred_tap_iron']])
    with (MODEL/'champion_iron.csv').open(encoding='utf-8-sig') as f:
        ids = [l.split(',')[0] for l in f.read().splitlines()[1:]]
    p = Path(out) if out else Path.cwd()/'result.csv'
    with open(p, 'w', newline='', encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\\n')
        for sid, ir, tt in zip(ids, iron, raw): f.write('%s,%.10f,%.10f\\n' % (sid, ir, tt))
    return p
if __name__ == '__main__':
    q = assemble(sys.argv[1] if len(sys.argv) > 1 else None)
    print('wrote', q, hashlib.sha256(q.read_bytes()).hexdigest())
''', encoding="utf-8")
np.save(OUT/"evidence"/"reference_t2_time.npy", t2_time)
a, b = ROOT/"va.csv", ROOT/"vb.csv"
subprocess.run([sys.executable, str(OUT/"code"/"assemble.py"), str(a)], check=True)
subprocess.run([sys.executable, str(OUT/"code"/"assemble.py"), str(b)], check=True)
ha, hb = hashlib.sha256(a.read_bytes()).hexdigest(), hashlib.sha256(b.read_bytes()).hexdigest()
import csv as _c
def col(p, i):
    with open(p, encoding="utf-8-sig", newline="") as fh: return [r[i] for r in list(_c.reader(fh))[1:]]
print("bytes_identical:", ha == hb)
print("iron_identical:", col(a,1) == col(t2csv,1), "ids_identical:", col(a,0) == col(t2csv,0))
import zipfile
zp = Path("D:/AI+钢铁1/求放过_T2_A06_322_submission.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(a, "result.csv")
print("ZIP:", zp.name, hashlib.sha256(zp.read_bytes()).hexdigest())
print("result_sha:", hashlib.sha256(zipfile.ZipFile(zp).read("result.csv")).hexdigest())
(OUT/"evidence"/"fold_evidence.json").write_text(json.dumps({"recipe":"0.4*T2 + 0.6*mean(top12 members), level-neutralised",
  "grid2_best": {"arm":"a0.6_k12_mae","sel":-0.02742,"sel_neg":10,"conf":-0.02469,"conf_neg":10,"test":-0.02892,"test_neg":10},
  "protocol":"selection seeds1-2 / confirmation seeds3-4 / HELD-OUT seeds5-6, 5 folds each, level-neutral",
  "note":"fold space; deployment halves the deviation via the 0.5*MDV2 composition"}, ensure_ascii=False, indent=1), encoding="utf-8")
