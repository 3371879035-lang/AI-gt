import zipfile, collections, json
from pathlib import Path
G = Path(r'D:\AI+钢铁\work\repro\gh')
for nm in ['full-iron-three.zip','full-iron-five.zip']:
    z = zipfile.ZipFile(G/nm)
    names = z.namelist()
    print('===', nm, len(names))
    for n in names: print('   %-90s %d' % (n, z.getinfo(n).file_size))
    for n in names:
        if n.endswith('.json'):
            try:
                d = json.loads(z.read(n).decode('utf-8'))
                print('---', n); print(json.dumps(d, ensure_ascii=False, indent=1)[:1600])
            except Exception as e: print('   (raw)', n, str(e)[:60])
