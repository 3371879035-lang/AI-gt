import zipfile, collections, json
from pathlib import Path
for n in ['cold-postcutoff-0_inner.zip','cold-postcutoff-2_inner.zip']:
    z = zipfile.ZipFile(Path(r'D:\AI+钢铁\work\repro\gh')/n)
    names = z.namelist()
    lvl = collections.Counter('/'.join(x.split('/')[:4]) for x in names)
    print('===', n, len(names))
    for k,v in lvl.most_common(15): print('   %-58s %d' % (k,v))
    cat = [x for x in names if x.endswith('CATALOGUE.json')]
    print('   catalogue:', cat)
    if cat:
        d = json.loads(z.read(cat[0]).decode('utf-8'))
        print('   tasks=', len(d.get('tasks',[])), 'aliases=', len(d.get('aliases',[])), 'skipped=', len(d.get('skipped',[])))
        stages = collections.Counter(a['stage'] for a in d['aliases'])
        print('   stages:', dict(stages))
