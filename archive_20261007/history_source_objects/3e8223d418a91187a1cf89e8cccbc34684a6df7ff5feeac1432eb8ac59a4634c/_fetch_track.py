import requests, re
from pathlib import Path
url="https://www.aicomp.cn/tracks/tracks-6/4177.html"
r=requests.get(url,timeout=30); r.encoding=r.apparent_encoding or "utf-8"
out=Path(r"D:\AI+钢铁5\_rules_text"); out.mkdir(exist_ok=True)
(out/"tracks-6_4177.html").write_text(r.text,encoding="utf-8")
# 去标签取正文
try:
    from bs4 import BeautifulSoup
    soup=BeautifulSoup(r.text,"html.parser")
    for t in soup(["script","style"]): t.decompose()
    txt=soup.get_text("\n",strip=True)
except Exception:
    txt=re.sub(r"<[^>]+>","\n",r.text)
txt=re.sub(r"\n{3,}","\n\n",txt)
(out/"tracks-6_4177.txt").write_text(txt,encoding="utf-8")
print("HTTP",r.status_code,"HTML",len(r.text),"正文",len(txt))
print("="*60)
print(txt[:3000])
