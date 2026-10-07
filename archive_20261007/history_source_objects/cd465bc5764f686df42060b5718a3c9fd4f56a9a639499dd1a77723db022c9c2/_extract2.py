from pypdf import PdfReader
from pathlib import Path
out=Path(r"D:\AI+钢铁5\_rules_text"); out.mkdir(exist_ok=True)
for p in sorted(Path(r"D:\AI+钢铁1\repro_repo\work\official_audit_20260919").glob("official_*.pdf")):
    try:
        r=PdfReader(str(p))
        t="".join((pg.extract_text() or "") for pg in r.pages)
        t=t.encode("utf-8","replace").decode("utf-8")
        f=out/(p.stem+".txt"); f.write_text(t,encoding="utf-8")
        print("%-12s 页数 %d 字符 %d"%(p.stem,len(r.pages),len(t)))
    except Exception as e:
        print(p.stem,"失败",e)
