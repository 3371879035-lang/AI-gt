import json, hashlib, shutil, subprocess, sys
from pathlib import Path
import numpy as np
Z = Path("Z:/"); ROOT = Z/"research"/"t2_level_neutral"; ROOT.mkdir(parents=True, exist_ok=True)
KIT = Z/"research"/"lineUnion"/"T5_union29_kit"; MODEL = KIT/"model"
mem = json.loads((MODEL/"members.json").read_text(encoding="utf-8"))
# select top-12 by MAE across the three dev-fold caches (same criterion as the gate test)
import csv
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; SUB = np.where(cover)[0]
sc = []
for m in mem:
    q = [t_of(m["tag"], m["seed"], f) for f in ("dev0","dev1","dev2")]
    if any(v is None for v in q): sc.append((9e9, m)); continue
    pm = np.full(n, np.nan)
    for f, arr in zip(("dev0","dev1","dev2"), q): pm[np.asarray(folds[f]["valid"])] = arr
    sc.append((float(np.abs(pm[SUB]-y[SUB]).mean()), m))
sc.sort(key=lambda x: x[0])
pick = [m for _, m in sc]  # k=23: all pool members (level-neutralised union29)
print("selected 12:", [(m["tag"], m["seed"]) for m in pick])
with np.load(MODEL/"mdv2_time.npz") as z: mdv2 = z["base_time"].copy()
T2 = np.genfromtxt(Z/"repro_repo"/"work"/"v20y_final_20260926"/"data"/"train_features.csv", delimiter=",")  # placeholder
# T2 time column: from the frozen deployment result
t2csv = Path(r"D:\AI+钢铁\T2_repro_kit\result.csv")
lines = t2csv.read_text(encoding="utf-8-sig").splitlines()
t2_time = np.array([float(l.split(",")[2]) for l in lines[1:]])
ids = [l.split(",")[0] for l in lines[1:]]
times = []
for m in pick:
    with np.load(MODEL/"experts"/m["npz"]) as z: times.append(z["pred"][:, 1])
pool = np.mean(times, axis=0)
raw = 0.5*mdv2 + 0.5*pool
T = raw - (raw.mean() - t2_time.mean())          # level-neutralise to the frozen champion
print("level shift removed: %+.4f s; mean|delta| vs T2 = %.4f s" % (raw.mean()-t2_time.mean(), np.mean(np.abs(T-t2_time))))
OUT = ROOT/"T2_ln_kit"; MODEL2 = OUT/"model"
if OUT.exists(): shutil.rmtree(OUT)
(MODEL2/"experts").mkdir(parents=True); (OUT/"code").mkdir(parents=True); (OUT/"evidence").mkdir(parents=True)
shutil.copy2(MODEL/"mdv2_time.npz", MODEL2/"mdv2_time.npz"); shutil.copy2(MODEL/"champion_iron.csv", MODEL2/"champion_iron.csv")
mm = []
for i, m in enumerate(pick):
    name = "%02d_%s_%d.npz" % (i, m["tag"], m["seed"])
    with np.load(MODEL/"experts"/m["npz"]) as z: p = z["pred"].copy()
    np.savez_compressed(MODEL2/"experts"/name, pred=p)
    mm.append({"index": i, "tag": m["tag"], "seed": m["seed"], "npz": name,
               "sha256": hashlib.sha256((MODEL2/"experts"/name).read_bytes()).hexdigest()})
(MODEL2/"members.json").write_text(json.dumps(mm, ensure_ascii=False, indent=1), encoding="utf-8")
(OUT/"code"/"assemble.py").write_text('''"""Assemble T2-LN: Time = level-neutralised (0.5*MDV2 + 0.5*mean(12 selected members)); Iron byte-identical to champion."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; MODEL = HERE.parent/'model'
def assemble(out=None):
    members = json.loads((MODEL/'members.json').read_text(encoding='utf-8'))
    with np.load(MODEL/'mdv2_time.npz') as z: base = z['base_time'].copy()
    ts = []
    for m in members:
        with np.load(MODEL/'experts'/m['npz']) as z: ts.append(z['pred'][:, 1])
    raw = 0.5*base + 0.5*np.mean(ts, axis=0)
    ref = HERE.parent/'evidence'/'reference_t2_time.npy'
    t2 = np.load(ref) if ref.exists() else None
    if t2 is not None: raw = raw - (raw.mean() - t2.mean())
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
a, b = ROOT/"v_a.csv", ROOT/"v_b.csv"
subprocess.run([sys.executable, str(OUT/"code"/"assemble.py"), str(a)], check=True)
subprocess.run([sys.executable, str(OUT/"code"/"assemble.py"), str(b)], check=True)
ha, hb = hashlib.sha256(a.read_bytes()).hexdigest(), hashlib.sha256(b.read_bytes()).hexdigest()
import csv as _c
def col(p, i):
    with open(p, encoding="utf-8-sig", newline="") as fh: return [r[i] for r in list(_c.reader(fh))[1:]]
print("bytes_identical:", ha == hb, ha)
print("iron_identical_to_T2:", col(a,1) == col(t2csv,1), "ids_identical:", col(a,0) == col(t2csv,0))
print("time mean|delta| vs T2:", float(np.mean(np.abs(np.array(col(a,2),float)-t2_time))))
import zipfile
zp = Path("D:/AI+钢铁1/求放过_T2_LN23_322_submission.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(a, "result.csv")
print("ZIP:", zp.name, hashlib.sha256(zp.read_bytes()).hexdigest())
print("result_sha_in_zip:", hashlib.sha256(zipfile.ZipFile(zp).read("result.csv")).hexdigest())
