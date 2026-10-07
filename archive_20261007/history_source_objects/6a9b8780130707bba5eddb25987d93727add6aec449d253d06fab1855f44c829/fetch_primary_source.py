from pathlib import Path
import json,urllib.request,hashlib
O=Path(__file__).resolve().parent;D=O/'AUTHOR_REFERENCE';D.mkdir(exist_ok=True)
req=urllib.request.Request('https://api.github.com/repos/s9xie/DSN/git/trees/master?recursive=1',headers={'User-Agent':'source-only-research-audit'})
tree=json.loads(urllib.request.urlopen(req,timeout=20).read());commit=tree['sha']; candidates=[x['path'] for x in tree['tree'] if x['path'].endswith('.prototxt') and ('cifar' in x['path'].lower() or 'dsn' in x['path'].lower())]
print(json.dumps(dict(commit=commit,candidates=candidates[:20])))
records=[]
for p in ['README.md']+[x for x in candidates if 'train' in x.lower()][:1]:
 url=f'https://raw.githubusercontent.com/s9xie/DSN/{commit}/{p}';raw=urllib.request.urlopen(url,timeout=20).read();raw.decode('utf-8');dest=D/p.replace('/','__');dest.write_bytes(raw);records.append(dict(url=url,path=p,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),executed=False))
(D/'PROVENANCE.json').write_text(json.dumps(dict(commit=commit,records=records,no_data_or_weights=True,interpretation='Author companion loss routes gradient to intermediate representation; classification-specific DSN is architectural inspiration, not reproduction or regression benefit evidence.'),indent=2),encoding='utf-8')
