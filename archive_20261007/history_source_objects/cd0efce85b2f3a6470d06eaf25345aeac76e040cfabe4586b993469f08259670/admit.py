import json, hashlib, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\cpu_residual_diagnosis_v2")
checks, failed = [], []

def ck(name, ok, detail=None):
    rec = {"name": name, "pass": bool(ok)}
    if detail is not None:
        rec["detail"] = detail
    checks.append(rec)
    if not ok:
        failed.append(name)

for name in ("runner.py", "CAPSULE_MANIFEST.json", "DIAGNOSIS.json"):
    ck("exists:" + name, (ROOT / name).is_file())
q = subprocess.run([sys.executable, "-X", "utf8", "-B", "-m", "py_compile", str(ROOT / "runner.py")], capture_output=True, text=True)
ck("py_compile", q.returncode == 0, q.stderr[-500:])
for d in range(3):
    p = ROOT / "caps" / f"dev{d}.npz"
    ck(f"capsule:{d}", p.is_file())
    if not p.is_file():
        continue
    z = np.load(p, allow_pickle=False)
    ck(f"schema:{d}", z["schema"].reshape(-1).tolist() == ["cpu_residual_diagnosis_capsule_v2"])
    ck(f"raw22:{d}", all(z[k].shape[1] == 22 for k in ("X_a", "X_b", "X_t", "X_v")))
    ck(f"query_no_labels:{d}", not any("label" in k.lower() or k in ("y_v", "outer_y", "test_y") for k in z.files))
    r = subprocess.run([sys.executable, "-X", "utf8", "-B", str(ROOT / "runner.py"), "--capsule", str(p)], capture_output=True, text=True)
    try:
        out = json.loads(r.stdout)
    except Exception:
        out = {}
    ck(f"dry:{d}", r.returncode == 0 and out.get("effective_threads") == 20 and out.get("query_labels_loaded") is False, r.stderr[-500:])
m = json.loads((ROOT / "CAPSULE_MANIFEST.json").read_text(encoding="utf8"))
ck("manifest_query_labels_absent", m.get("outer_query_labels_present") is False)
ck("manifest_threads", m.get("effective_threads") == 20)
hashes = {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in ("runner.py", "CAPSULE_MANIFEST.json", "DIAGNOSIS.json")}
out = {"schema": "cpu_residual_diagnosis_admission_v2", "status": "ADMITTED_FOR_LOCAL_RUN" if not failed else "BLOCKED", "checks": checks, "failed_checks": failed, "workers": 10, "threads_per_worker": 2, "effective_threads": 20, "query_labels_loaded": False, "outer_labels_uploaded": False, "source_hashes": hashes, "candidate_zip_created": False}
(ROOT / "ADMISSION.json").write_text(json.dumps(out, indent=2), encoding="utf8")
print(json.dumps(out, indent=2))
sys.exit(1 if failed else 0)
