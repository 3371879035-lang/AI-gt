import re, html, json
from pathlib import Path
raw = Path(r'X:\work\repro\notice5248.html').read_text(encoding='utf-8', errors='replace')
links = re.findall(r'href="([^"]+\.(?:pdf|docx?|xlsx?|zip|rar))"', raw, re.I)
print('ATTACHMENTS:', json.dumps(sorted(set(links)), ensure_ascii=True))
m = re.search(r'<div class="article-content">(.*?)</div>\s*</div>', raw, re.S)
body = m.group(1) if m else raw
body = re.sub(r'<[^>]+>', ' ', body)
txt = html.unescape(body)
txt = re.sub(r'[ \t\u3000]+', ' ', txt)
lines = [l.strip() for l in txt.splitlines() if l.strip()]
Path(r'X:\work\repro\notice5248.txt').write_text('\n'.join(lines), encoding='utf-8')
print('LINES:', len(lines))
keys = ['submit', 'name', 'format']
kw = ['\u63d0\u4ea4\u8981\u6c42', '\u547d\u540d', '\u683c\u5f0f', '\u538b\u7f29\u5305', '\u4f5c\u54c1\u6587\u6863', '\u62a5\u540d\u7cfb\u7edf']
for l in lines:
    if any(k in l for k in kw):
        print('>>', l[:240].encode('unicode_escape').decode('ascii'))
