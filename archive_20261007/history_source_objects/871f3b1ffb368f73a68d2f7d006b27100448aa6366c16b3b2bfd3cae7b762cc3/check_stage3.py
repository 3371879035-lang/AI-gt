import json
from pathlib import Path
ST = Path(r'D:\AI+钢铁\repro_repo\_stage')
W = Path(r'D:\AI+钢铁\repro_repo\work')
def find(d, keys):
    out={}
    def w(o,p=''):
        if isinstance(o,dict):
            for k,v in o.items():
                if k in keys and not isinstance(v,(dict,list)): out[p+'/'+k]=v
                if isinstance(v,(dict,list)): w(v,p+'/'+str(k))
        elif isinstance(o,list):
            for i,v in enumerate(o[:40]): w(v,p+'[%d]'%i)
    w(d); return out
# r14 graph: compare selected_state_sha256
res=json.loads((W/'agent_dream_20260927_v2/R14_RESULTS.json').read_text(encoding='utf-8'))
want={k:v for k,v in find(res,{'selected_state_sha256'}).items()}
got={}
for p in (ST/'structural_dream_20260927_r14_graph/runs/dev0/jobs').glob('*/result.json'):
    d=json.loads(p.read_text(encoding='utf-8'))
    for k,v in find(d,{'selected_state_sha256'}).items(): got[p.parent.name+'/'+k]=v
print('r14 expected hashes:', len(want), ' got:', len(got))
match=sum(1 for k,v in want.items() if any(g==v for g in got.values()))
print('r14 matching hash values:', match)
ok=0; bad=0
for p in sorted((ST/'structural_dream_20260927_r14_graph/runs/dev0/jobs').glob('*/result.json')):
    d=json.loads(p.read_text(encoding='utf-8'))
    print('   %-28s %s' % (p.parent.name, d.get('status')))
print()
# r15
r15=json.loads((W/'agent_dream_20260927_v2/R15_RESULTS.json').read_text(encoding='utf-8'))
def walk(o,p='',depth=0):
    if depth>3 or not isinstance(o,(dict,list)): return
    if isinstance(o,dict):
        for k,v in list(o.items())[:10]:
            if isinstance(v,(dict,list)): walk(v,p+'/'+k,depth+1)
            else: print('   r15',p+'/'+k,'=',v)
    else: walk(o[0],p+'[0]',depth+1)
walk(r15)
print('   --- new r15 jobs ---')
for p in sorted((ST/'structural_dream_20260927_r15_topology_transfer/runs/dev0/jobs').glob('*/result.json')):
    d=json.loads(p.read_text(encoding='utf-8'))
    print('   %-28s %s' % (p.parent.name, d.get('status')))
