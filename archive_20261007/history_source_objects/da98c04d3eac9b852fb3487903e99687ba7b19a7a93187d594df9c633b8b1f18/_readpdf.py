from pypdf import PdfReader
from pathlib import Path
cands=[
 r"C:\Users\huani\.dsh\attachments\v1\files\ef\ef4e345fa901274fdb82ba0c15cf9297301233144faa733ea96085eaa752ecf4\产业命题赛（AI＋钢铁）复赛作品提交要求.pdf",
 r"D:\AI+钢铁1\repro_repo\work\official_audit_20260919\official_1.pdf",
 r"D:\AI+钢铁1\repro_repo\work\official_audit_20260919\official_2.pdf",
]
for c in cands:
    p=Path(c)
    print("="*70); print("文件:",p.name,"存在:",p.exists())
    if not p.exists(): continue
    try:
        r=PdfReader(str(p)); print("页数:",len(r.pages))
        for i,pg in enumerate(r.pages[:4]):
            t=pg.extract_text() or ""
            print("--- 第%d页 ---"%(i+1)); print(t[:1500])
    except Exception as e:
        print("解析失败:",e)
