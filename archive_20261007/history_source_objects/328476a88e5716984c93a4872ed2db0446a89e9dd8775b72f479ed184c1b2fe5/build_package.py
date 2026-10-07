from pathlib import Path
import shutil, json, hashlib

HERE = Path(__file__).resolve().parent
DATA = Path(r"D:\AI+钢铁2\research\20261002_until22\data")
PKG = HERE / "remote_package"
if PKG.exists():
    shutil.rmtree(PKG)
(PKG / "parents_w07").mkdir(parents=True)
shutil.copy2(HERE / "runner_k4.py", PKG / "runner.py")
shutil.copy2(HERE / "FREEZE.json", PKG / "FREEZE.json")
shutil.copy2(DATA / "dataset.npz", PKG / "dataset.npz")
shutil.copy2(DATA / "protocol.json", PKG / "protocol.json")
shutil.copy2(DATA / "warm_experts" / "source" / "distribution.py", PKG / "distribution.py")
for dev in ("dev0", "dev1", "dev2"):
    (PKG / "parents_w07" / dev).mkdir(parents=True)
    shutil.copy2(DATA / "parents_w07" / dev / "predictions.npz", PKG / "parents_w07" / dev / "predictions.npz")
manifest = {"schema": "cj_om_k4_remote_package_v1", "files": {}}
for p in sorted(PKG.rglob("*")):
    if p.is_file():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        manifest["files"][p.relative_to(PKG).as_posix()] = {"sha256": h, "bytes": p.stat().st_size}
(PKG / "PACKAGE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"package": str(PKG), "files": len(manifest["files"]), "bytes": sum(v["bytes"] for v in manifest["files"].values())}))
