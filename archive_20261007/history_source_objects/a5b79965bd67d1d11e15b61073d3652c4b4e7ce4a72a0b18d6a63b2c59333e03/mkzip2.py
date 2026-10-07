import zipfile
from pathlib import Path
src=Path(r"Z:\SUBMIT_MATERIALS"); dst=Path(r"Z:\SUBMIT_MATERIALS.zip")
if dst.exists(): dst.unlink()
n=0
with zipfile.ZipFile(dst,"w",zipfile.ZIP_DEFLATED) as z:
    for p in sorted(src.rglob("*")):
        if p.is_dir(): continue
        z.write(p, p.relative_to(src).as_posix()); n+=1
print("entries:",n,"size %.2f MB"%(dst.stat().st_size/1e6))
with zipfile.ZipFile(dst) as z:
    names=z.namelist(); print("root files:",[x for x in names if "/" not in x][:6])