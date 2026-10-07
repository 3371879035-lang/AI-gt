import re, html
from pathlib import Path
raw = Path(r'D:\AI+钢铁\_track4177_live.html').read_text(encoding='utf-8', errors='replace')
m = re.search(r'<div class="article-content">(.*?)</div>\s*</div>', raw, re.S)
body = m.group(1) if m else raw
body = re.sub(r'<script.*?</script>', ' ', body, flags=re.S)
body = re.sub(r'<style.*?</style>', ' ', body, flags=re.S)
body = re.sub(r'<br\s*/?>', '\n', body)
body = re.sub(r'</(p|h6|li|ol|ul|div|tr|td)>', '\n', body)
txt = html.unescape(re.sub(r'<[^>]+>', ' ', body))
txt = re.sub(r'[ \t\u3000]+', ' ', txt)
lines = [l.strip() for l in txt.splitlines() if l.strip()]
out = '\n'.join(lines)
Path(r'D:\AI+钢铁\_track4177_live.txt').write_text(out, encoding='utf-8')
old = Path(r'D:\AI+钢铁\_track4177.txt').read_text(encoding='utf-8', errors='replace')
sections = ['提交要求','开发环境','可复现','复赛、半决赛提交内容','提交规范','提交限制','推理时长','依赖']
for s in sections:
    print('###', s)
    for i,l in enumerate(lines):
        if s in l:
            print('   ', l[:300])
            for k in range(1,4):
                if i+k < len(lines) and s not in lines[i+k]: print('       ', lines[i+k][:300])
    print()
