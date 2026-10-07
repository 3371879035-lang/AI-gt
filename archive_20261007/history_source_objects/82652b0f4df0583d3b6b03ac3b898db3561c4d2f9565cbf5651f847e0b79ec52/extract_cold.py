import zipfile, collections, io, json
from pathlib import Path
G = Path(r'D:\AI+钢铁\work\repro\gh')
for nm in ['cold-postcutoff-0.zip','cold-postcutoff-2.zip','cold-postcutoff-caches.zip']:
    p = G/nm
    if not p.exists() or p.stat().st_size < 1000: continue
    outer = zipfile.ZipFile(p)
    inner = [n for n in outer.namelist() if n.endswith('.zip') and 'cold_' in n]
    if not inner: print(nm,'no inner zip'); continue
    data = outer.read(inner[0])
    z = zipfile.ZipFile(io.BytesIO(data))
    names = z.namelist()
    top = collections.Counter('/'.join(n.split('/')[:2]) for n in names)
    print('===', nm, 'inner entries', len(names))
    for k,v in top.most_common(12): print('    %-60s %d' % (k,v))
    out = G/nm.replace('.zip','_inner.zip')
    out.write_bytes(data)
    print('    ->', out)
