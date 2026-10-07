from pathlib import Path
from collections import defaultdict
import zipfile, hashlib, json
ROOT = Path(__file__).resolve().parent
SRC = Path(r'D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-作品材料.zip')
groups = defaultdict(lambda: {'files': 0, 'bytes': 0, 'compressed_bytes': 0})
hashes = defaultdict(list)
items = []
with zipfile.ZipFile(SRC) as z:
    for i in z.infolist():
        if i.is_dir(): continue
        rel = '/'.join(i.filename.replace('\\','/').split('/')[1:])
        parts = rel.split('/')
        for depth in (1,2,3,4):
            key = '/'.join(parts[:depth])
            if len(parts) < depth: continue
            g = groups[key]
            g['files'] += 1; g['bytes'] += i.file_size; g['compressed_bytes'] += i.compress_size
        h = hashlib.sha256(z.read(i)).hexdigest()
        rec = {'path': rel, 'bytes': i.file_size, 'compressed_bytes': i.compress_size, 'sha256': h}
        hashes[h].append(rec); items.append(rec)
dups = [v for v in hashes.values() if len(v) > 1]
dups.sort(key=lambda v: v[0]['bytes'] * (len(v)-1), reverse=True)
out = {'source_zip': str(SRC), 'zip_sha256': hashlib.sha256(SRC.read_bytes()).hexdigest(),
       'file_count': len(items), 'raw_bytes': sum(i['bytes'] for i in items),
       'compressed_file_bytes': sum(i['compressed_bytes'] for i in items), 'groups': dict(groups),
       'duplicate_groups': dups, 'theoretical_duplicate_raw_bytes': sum(v[0]['bytes']*(len(v)-1) for v in dups),
       'items': items, 'warning': 'Hash-identical does not mean either path can be removed; runtime dependencies require review.'}
(ROOT/'evidence'/'model_bundle_inventory.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k:out[k] for k in ('zip_sha256','file_count','raw_bytes','compressed_file_bytes','theoretical_duplicate_raw_bytes')},ensure_ascii=False))
print('GROUPS')
for k,v in sorted(groups.items()):
    if k.count('/') <= 2 and v['files'] > 1: print(json.dumps({'path':k,**v},ensure_ascii=False))
print('TOP_DUPLICATES')
for v in dups[:12]: print(json.dumps(v,ensure_ascii=False))
