from pypdf import PdfReader
from pathlib import Path
out=Path(r"D:\AI+钢铁5\_rules_text"); out.mkdir(exist_ok=True)
srcs=[r"C:\Users\huani\.dsh\attachments\v1\files\ef\ef4e345fa901274fdb82ba0c15cf9297301233144faa733ea96085eaa752ecf4\产业命题赛（AI＋钢铁）复赛作品提交要求.pdf"]
srcs+= [str(p) for p in Path(r"D:\AI+钢铁1\repro_repo\work\official_audit_20260919").glob("official_*.pdf")]
for s in srcs:
    p=Path(s)
    if not p.exists(): print("缺失",p); continue
    r=PdfReader(str(p)); txt="\n".join((pg.extract_text() or "") for pg in r.pages)
    f=out/(p.stem+".txt"); f.write_text(txt,encoding="utf-8")
    print("%-14s 页数 %d -> %s (%d 字符)"%(p.stem,len(r.pages),f.name,len(txt)))
