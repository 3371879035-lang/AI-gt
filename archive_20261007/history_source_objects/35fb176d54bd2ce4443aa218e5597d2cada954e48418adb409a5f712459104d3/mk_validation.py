import hashlib, json
from pathlib import Path
M=Path(r"Z:\SUBMIT_MATERIALS")
lines=[]
for p in sorted((M/"01_result").iterdir()):
    if p.suffix==".zip":
        inner=hashlib.sha256(__import__("zipfile").ZipFile(p).read("result.csv")).hexdigest()
        lines.append("%s\n  zip_sha256  %s\n  csv_sha256  %s"%(p.name,hashlib.sha256(p.read_bytes()).hexdigest(),inner))
(M/"VALIDATION.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
print("\n".join(lines))