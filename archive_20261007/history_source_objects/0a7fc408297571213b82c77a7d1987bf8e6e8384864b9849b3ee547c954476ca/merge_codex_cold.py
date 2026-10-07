import zipfile, io, json, collections
from pathlib import Path
G = Path(r'X:\work\repro\gh')
DST = G/'codex_cold'; DST.mkdir(exist_ok=True)
shards = ['cold-postcutoff-0.zip','cold-postcutoff-1.zip','cold-postcutoff-2.zip','cold-postcutoff-3.zip','cold-postcutoff-caches.zip']
total = 0; per = {}
for s in shards:
    p = G/s
    if not p.exists(): continue
    outer = zipfile.ZipFile(p)
    inners = [n for n in outer.namelist() if n.endswith('.zip') and 'cold_' in n]
    if not inners: print('no inner in', s); continue
    inner = zipfile.ZipFile(io.BytesIO(outer.read(inners[0])))
    n = 0
    for name in inner.namelist():
        if '/runs/' not in name: continue
        parts = name.split('/runs/')[1].split('/')
        key = parts[0]; rest = '/'.join(parts[1:])
        if not rest or rest.endswith('/'): continue
        out = DST/key/rest
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(inner.read(name)); n += 1
    per[s] = n; total += n
    cat = [name for name in inner.namelist() if name.endswith('CATALOGUE.json')]
    if cat:
        d = json.loads(inner.read(cat[0]).decode('utf-8'))
        (DST/'CATALOGUE.json').write_text(json.dumps(d, ensure_ascii=False), encoding='utf-8')
print('merged files:', total, per)
ks = [d.name for d in DST.iterdir() if d.is_dir()]
print('codex task dirs:', len(ks), ' with result.json:', len(list(DST.glob('*/result.json'))), ' with prediction.npz:', len(list(DST.glob('*/prediction.npz'))))
