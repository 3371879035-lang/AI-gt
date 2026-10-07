import hashlib, shutil, zipfile
from pathlib import Path
src = Path(r"Z:\research\t2_w07\va.csv")
inner = hashlib.sha256(src.read_bytes()).hexdigest()
print("inner result.csv sha:", inner, "(expect 21d95fdf...)")
tmp = Path(r"D:\AI+钢铁1\_upload_w07"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True, exist_ok=True)
shutil.copy2(src, tmp/"result.csv")
zp = Path(r"D:\AI+钢铁1\求放过_T2W07_bf_tap_predict_round2.zip")
if zp.exists(): zp.unlink()
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf: zf.write(tmp/"result.csv", "result.csv")
print("upload zip:", zp.name)
print("zip sha   :", hashlib.sha256(zp.read_bytes()).hexdigest())
print("inner sha :", hashlib.sha256(zipfile.ZipFile(zp).read("result.csv")).hexdigest())
print("entries   :", zipfile.ZipFile(zp).namelist())
