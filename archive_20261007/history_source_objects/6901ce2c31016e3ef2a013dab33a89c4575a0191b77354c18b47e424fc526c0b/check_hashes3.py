import json, re
from pathlib import Path
ST = Path(r'D:\AI+钢铁\repro_repo\_stage')
W = Path(r'D:\AI+钢铁\repro_repo\work')
H = re.compile(r'^[0-9a-f]{64}$')
def sha_set(o, acc):
    if isinstance(o,dict):
        for k,v in o.items():
            if isinstance(v,str) and H.match(v): acc.add(v)
            else: sha_set(v,acc)
    elif isinstance(o,list):
        for v in o: sha_set(v,acc)
for rnd, resfile in (('structural_dream_20260927_r14_graph','agent_dream_20260927_v2/R14_RESULTS.json'),
                     ('structural_dream_20260927_r15_topology_transfer','agent_dream_20260927_v2/R15_RESULTS.json')):
    exp=set(); sha_set(json.loads((W/resfile).read_text(encoding='utf-8')), exp)
    got=set()
    for p in (ST/rnd/'runs/dev0/jobs').glob('*/result.json'):
        sha_set(json.loads(p.read_text(encoding='utf-8')), got)
    inter = exp & got
    print('%-46s expected_sha=%2d  mine=%2d  common=%2d' % (rnd, len(exp), len(got), len(inter)))
    missing=[h for h in exp if h not in got]
    print('    expected-but-absent: %d %s' % (len(missing), [m[:12] for m in missing[:6]]))
