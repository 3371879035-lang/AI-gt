import json
from pathlib import Path
W = Path(r'D:\AI+钢铁\repro_repo\work')
for f in ['agent_dream_20260927_v2/R14_RESULTS.json','agent_dream_20260927_v2/R15_RESULTS.json']:
    p=W/f
    print('===',f, p.exists())
    if not p.exists(): continue
    d=json.loads(p.read_text(encoding='utf-8'))
    def walk(o,path='',depth=0):
        if depth>2: return
        if isinstance(o,dict):
            for k,v in list(o.items())[:12]:
                if isinstance(v,(dict,list)): walk(v,path+'/'+k,depth+1)
                else: print('   ',path+'/'+k,'=',v)
        elif isinstance(o,list) and o:
            walk(o[0],path+'[0]',depth+1)
    walk(d)
