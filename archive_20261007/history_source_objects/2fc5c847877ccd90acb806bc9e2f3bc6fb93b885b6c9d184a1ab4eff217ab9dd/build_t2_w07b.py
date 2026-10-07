import json, hashlib, shutil, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
Z = Path("Z:/"); ROOT = Z/"research"/"t2_w07b"; ROOT.mkdir(parents=True, exist_ok=True)
KIT = Z/"research"/"lineUnion"/"T5_union29_kit"/"model"
mem = json.loads((KIT/"members.json").read_text(encoding="utf-8"))
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; SUB = np.where(np.isfinite(parent_t))[0]
# selection: top-16 by MAE over the pooled three-fold caches (same criterion as the ledger best)
sc = []
for m in mem:
    pm = np.full(n, np.nan)
    for f in ("dev0","dev1","dev2"):
        arr = t_of(m["tag"], m["seed"], f)
        if arr is not None: pm[np.asarray(folds[f]["valid"])] = arr
    sc.append((float(np.abs(pm[SUB]-y[SUB]).mean()) if np.isfinite(pm[SUB]).all() else 9e9, m))
sc.sort(key=lambda t: t[0]); sel = [m for _, m in sc[:16]]
base6 = [m for m in mem if m["tag"] == "base"]
print("top16 size=%d (includes base seeds: %d) | base6 size=%d" % (len(sel), sum(1 for m in sel if m["tag"]=="base"), len(base6)))
with np.load(KIT/"mdv2_time.npz") as z: mdv2 = z["base_time"].copy()
t2csv = Path(r"D:\AI+钢铁\T2_repro_kit\result.csv")
lines = t2csv.read_text(encoding="utf-8-sig").splitlines()
t2_time = np.array([float(l.split(",")[2]) for l in lines[1:]])
ids = [l.split(",")[0] for l in lines[1:]]
iron = np.array([float(l.split(",")[1]) for l in lines[1:]])
def mean_time(ms): return np.stack([np.load(KIT/"experts"/m["npz"])["pred"][:, 1] for m in ms]).mean(0)
# INTENDED recipe
P = 0.7*mdv2 + 0.3*mean_time(base6)
raw = 0.5*P + 0.5*mean_time(sel)
T = raw - (raw.mean() - t2_time.mean())
print("intended: shift removed %+.4f s; mean|d| vs T2 %.4f" % (raw.mean()-t2_time.mean(), np.mean(np.abs(T-t2_time))))
# kit: unique members + index lists (fixes the duplicate-role bug)
uniq = []
def add(m):
    key = (m["tag"], m["seed"])
    if key not in add.seen:
        add.seen.add(key); uniq.append(m)
add.seen = set()
for m in base6 + sel: add(m)
roles_base = [uniq.index(next(u for u in uniq if (u["tag"],u["seed"])==(m["tag"],m["seed"]))) for m in base6]
roles_pool = [uniq.index(next(u for u in uniq if (u["tag"],u["seed"])==(m["tag"],m["seed"]))) for m in sel]
OUT = ROOT/"T2_W07b_kit"; M2 = OUT/"model"
shutil.rmtree(OUT, ignore_errors=True); (M2/"experts").mkdir(parents=True); (OUT/"code").mkdir(parents=True); (OUT/"evidence").mkdir(parents=True)
shutil.copy2(KIT/"mdv2_time.npz", M2/"mdv2_time.npz"); shutil.copy2(KIT/"champion_iron.csv", M2/"champion_iron.csv")
mm = []
for i, m in enumerate(uniq):
    name = "%02d_%s_%d.npz" % (i, m["tag"], m["seed"])
    shutil.copy2(KIT/"experts"/m["npz"], M2/"experts"/name)
    mm.append({"index": i, "tag": m["tag"], "seed": m["seed"], "npz": name})
(M2/"members.json").write_text(json.dumps(mm, ensure_ascii=False, indent=1), encoding="utf-8")
(M2/"roles.json").write_text(json.dumps({"base6": roles_base, "top16": roles_pool}), encoding="utf-8")
(OUT/"code"/"assemble.py").write_text('''"""T2-W07b: raw = 0.5*(0.7*MDV2 + 0.3*mean(base6)) + 0.5*mean(top16); level-neutralised; iron byte-identical."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; MODEL = HERE.parent/'model'
def mt(members, idxs):
    return np.stack([np.load(MODEL/'experts'/members[i]['npz'])['pred'][:, 1] for i in idxs]).mean(0)
def assemble(out=None):
    members = json.loads((MODEL/'members.json').read_text(encoding='utf-8'))
    roles = json.loads((MODEL/'roles.json').read_text(encoding='utf-8'))
    with np.load(MODEL/'mdv2_time.npz') as z: mdv2 = z['base_time'].copy()
    P = 0.7*mdv2 + 0.3*mt(members, roles['base6'])
    raw = 0.5*P + 0.5*mt(members, roles['top16'])
    t2 = np.load(HERE.parent/'evidence'/'reference_t2_time.npy')
    raw = raw - (raw.mean() - t2.mean())
    rows = np.genfromtxt(MODEL/'champion_iron.csv', delimiter=',', dtype=None, encoding='utf-8', names=True)
    ir = np.array([float(x) for x in rows['pred_tap_iron']])
    with (MODEL/'champion_iron.csv').open(encoding='utf-8-sig') as f:
        ids = [l.split(',')[0] for l in f.read().splitlines()[1:]]
    p = Path(out) if out else Path.cwd()/'result.csv'
    with open(p, 'w', newline='', encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\\n')
        for sid, a, b in zip(ids, ir, raw): f.write('%s,%.10f,%.10f\\n' % (sid, a, b))
    return p
if __name__ == '__main__':
    q = assemble(sys.argv[1] if len(sys.argv) > 1 else None)
    print('wrote', q, hashlib.sha256(q.read_bytes()).hexdigest())
''', encoding="utf-8")
np.save(OUT/"evidence"/"reference_t2_time.npy", t2_time)
a, b = ROOT/"va.csv", ROOT/"vb.csv"
subprocess.run([sys.executable, str(OUT/"code"/"assemble.py"), str(a)], check=True)
subprocess.run([sys.executable, str(OUT/"code"/"assemble.py"), str(b)], check=True)
ha = hashlib.sha256(a.read_bytes()).hexdigest(); hb = hashlib.sha256(b.read_bytes()).hexdigest()
import csv as _c
def col(p, i):
    with open(p, encoding="utf-8-sig", newline="") as fh: return [r[i] for r in list(_c.reader(fh))[1:]]
Tk = np.array(col(a, 2), float)
print("kit vs intended: mean|d| = %.6f s, max|d| = %.6f s" % (np.mean(np.abs(Tk-T)), np.max(np.abs(Tk-T))))
print("bytes_identical:", ha == hb, "| iron identical:", col(a,1) == col(t2csv,1), "| ids identical:", col(a,0) == ids)
import zipfile
zp = Path("D:/AI+钢铁1/求放过_T2W07b_bf_tap_predict_round2.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(a, "result.csv")
print("upload zip:", zp.name, hashlib.sha256(zp.read_bytes()).hexdigest())
print("inner sha :", hashlib.sha256(zipfile.ZipFile(zp).read("result.csv")).hexdigest())
