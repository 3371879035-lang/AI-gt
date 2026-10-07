import zipfile, os
from pathlib import Path
src=Path(r"Z:\GPU_KIT"); dst=Path(r"Z:\GPU_KIT2.zip")
if dst.exists(): dst.unlink()
with zipfile.ZipFile(dst,"w",zipfile.ZIP_DEFLATED) as z:
    for p in sorted(src.rglob("*")):
        if p.is_dir(): continue
        if p.name in ("probe.py",) or p.name.endswith(".zip"): continue
        arc=p.relative_to(src).as_posix()
        z.write(p, arc)
with zipfile.ZipFile(dst) as z:
    names=z.namelist(); print("entries:",len(names)); print("\n".join(names[:12]))