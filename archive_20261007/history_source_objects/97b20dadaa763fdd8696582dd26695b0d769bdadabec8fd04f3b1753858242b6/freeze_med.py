import json, hashlib, shutil, subprocess, sys
from pathlib import Path
import numpy as np
Z = Path("Z:/"); ROOT = Z/"research"/"lineUnion"
SRC, OUT = ROOT/"T5_union29_kit", ROOT/"T5_union29med_kit"
if OUT.exists(): shutil.rmtree(OUT)
shutil.copytree(SRC/"model", OUT/"model"); (OUT/"code").mkdir(parents=True); (OUT/"evidence").mkdir(parents=True)
(OUT/"code"/"assemble.py").write_text('''"""Assemble T5_union29med: Time = 0.5*MDV2 + 0.5*coordinate-wise MEDIAN of the 29 frozen dream-pool members.
Robust/nonlinear aggregation (decorrelated from the equal-weight candidate). Iron column byte-identical to champion."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; MODEL = HERE.parent/'model'
def assemble(out=None):
    members = json.loads((MODEL/'members.json').read_text(encoding='utf-8'))
    with np.load(MODEL/'mdv2_time.npz') as z: base = z['base_time'].copy()
    times = []
    for m in members:
        with np.load(MODEL/'experts'/m['npz']) as z:
            a = z['pred']
            if a.shape != (322, 2): raise ValueError(m['npz'])
            times.append(a[:, 1])
    t = 0.5*base + 0.5*np.median(np.stack(times), axis=0)
    rows = np.genfromtxt(MODEL/'champion_iron.csv', delimiter=',', dtype=None, encoding='utf-8', names=True)
    iron = np.array([float(x) for x in rows['pred_tap_iron']])
    with (MODEL/'champion_iron.csv').open(encoding='utf-8-sig') as f:
        ids = [l.split(',')[0] for l in f.read().splitlines()[1:]]
    p = Path(out) if out else Path.cwd()/'result.csv'
    with open(p, 'w', newline='', encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\\n')
        for sid, ir, tt in zip(ids, iron, t): f.write('%s,%.10f,%.10f\\n' % (sid, ir, tt))
    return p
if __name__ == '__main__':
    q = assemble(sys.argv[1] if len(sys.argv) > 1 else None)
    print('wrote', q, hashlib.sha256(q.read_bytes()).hexdigest())
''', encoding="utf-8")
(OUT/"evidence"/"fold_evidence.json").write_text(json.dumps({
    "variant": "union29_median",
    "fold_delta_seconds_vs_base6_parent": [-0.05291, -0.03226, -0.02432],
    "t": [-2.93, -1.96, -1.44], "pooled_delta_fold_space": -0.03650,
    "comparison": "equal-weight same pool: pooled -0.03763 t=(-2.27,-2.96,-1.23); RRSI weights: pooled -0.02223 (negative contribution)",
    "deployment_space_note": "deployment = 0.5*MDV2 + 0.5*pool statistic -> expectation halved",
    "pc_note": "PC state iteration measured marginal <=0.0005 s (same-weights K=0 vs K=3, 3 folds)"}, ensure_ascii=False, indent=1), encoding="utf-8")
a, b = ROOT/"verify_med_a.csv", ROOT/"verify_med_b.csv"
subprocess.run([sys.executable, str(OUT/"code"/"assemble.py"), str(a)], check=True)
subprocess.run([sys.executable, str(OUT/"code"/"assemble.py"), str(b)], check=True)
ha, hb = hashlib.sha256(a.read_bytes()).hexdigest(), hashlib.sha256(b.read_bytes()).hexdigest()
import csv
def col(p, i):
    with open(p, encoding="utf-8-sig", newline="") as fh: return [r[i] for r in list(csv.reader(fh))[1:]]
ref = ROOT/"a4ref.csv"
print("bytes_identical_rerun", ha == hb, ha)
print("iron_identical_to_A4_final", col(a, 1) == col(ref, 1), "ids_identical", col(a, 0) == col(ref, 0))
e = np.array(col(ROOT/"verify_a.csv", 2), float); m = np.array(col(a, 2), float)
print("median_vs_equal_time_meanabs", float(np.mean(np.abs(m-e))), "maxabs", float(np.max(np.abs(m-e))))
import zipfile
zp = Path("D:/AI+钢铁1/求放过_T5_union29med_322_submission.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(a, "result.csv")
print("zip", zp.name, hashlib.sha256(zp.read_bytes()).hexdigest())
print("result_sha_in_zip", hashlib.sha256(zipfile.ZipFile(zp).read("result.csv")).hexdigest())
(OUT/"evidence"/"verify.json").write_text(json.dumps({"sha256_result.csv": ha, "bytes_identical_rerun": ha == hb,
    "iron_identical_to_A4_final": col(a, 1) == col(ref, 1), "members": 29}, indent=1), encoding="utf-8")
