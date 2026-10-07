import zipfile, json
from pathlib import Path
p = Path(r'D:\AI+钢铁\work\repro\gh\cold-postcutoff-0.zip')
z = zipfile.ZipFile(p)
names = z.namelist()
print('entries:', len(names))
import collections
top = collections.Counter(n.split('/')[0] for n in names)
print('top-level:', dict(top))
for n in names[:25]: print('  ', n)
if any('SUMMARY' in n or 'summary' in n for n in names):
    for n in names:
        if 'SUMMARY' in n.upper():
            print('---', n); print(z.read(n).decode('utf-8')[:1500])
