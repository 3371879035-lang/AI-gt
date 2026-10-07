import urllib.request, urllib.parse, re, json
from pathlib import Path
raw = Path(r'X:\work\repro\notice5248.html').read_text(encoding='utf-8', errors='replace')
links = re.findall(r'href="([^"]+\.pdf)"', raw, re.I)
urls = sorted(set(links))
out = []
for u in urls:
    parts = urllib.parse.urlsplit(u)
    enc = urllib.parse.urlunsplit((parts.scheme, parts.netloc, urllib.parse.quote(parts.path), '', ''))
    name = Path(urllib.parse.unquote(parts.path)).name
    dst = Path(r'X:\work\repro')/name
    try:
        req = urllib.request.Request(enc, headers={'User-Agent': 'Mozilla/5.0'})
        data = urllib.request.urlopen(req, timeout=90).read()
        dst.write_bytes(data)
        out.append((name, len(data)))
    except Exception as e:
        out.append((name, 'ERR ' + str(e)[:80]))
for n, s in out:
    print('DOWNLOADED:', s, 'bytes  ->', n.encode('unicode_escape').decode('ascii'))
