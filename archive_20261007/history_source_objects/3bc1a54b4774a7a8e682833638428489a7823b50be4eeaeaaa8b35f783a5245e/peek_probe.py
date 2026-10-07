import zipfile, json
from pathlib import Path
p = Path(r'D:\AI+钢铁\work\repro\gh\environment_probe.zip')
z = zipfile.ZipFile(p)
print('entries:', z.namelist())
for n in z.namelist():
    if n.endswith('/'): continue
    data = z.read(n)
    try:
        d = json.loads(data.decode('utf-8'))
        print('---', n)
        print(json.dumps(d, ensure_ascii=False, indent=1)[:1800])
    except Exception:
        print('---', n, '(raw)', data[:400])
