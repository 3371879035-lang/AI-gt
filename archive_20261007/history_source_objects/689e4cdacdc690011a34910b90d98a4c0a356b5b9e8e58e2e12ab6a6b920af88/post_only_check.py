import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
R = Path(r'D:\AI+钢铁\repro_repo'); CST=timezone(timedelta(hours=8))
CUT = datetime.fromisoformat('2026-09-27T13:00:00+08:00')
PRE = {'structural_dream_20260927','structural_dream_20260927_r01','structural_dream_20260927_r02',
       'structural_dream_20260927_r03','structural_dream_20260927_r03_long','structural_dream_20260927_r03_hybrid',
       'structural_dream_20260927_r03_confirm'}
jobs=[]
for f in ('joblist_stage.json','joblist_stage2.json','joblist_stage3.json'):
    p=Path(r'D:\AI+钢铁\work\repro')/f
    if p.exists(): jobs += json.loads(p.read_text(encoding='utf-8'))
KEYS=('score','wmape_iron','wmape_time')
def stat(sel, tag):
    n=ex=mis=0; nocomp=[]
    for j in sel:
        if str(j.get('orig','')) in ('','.'): continue
        o=Path(j['orig']); nn=Path(j['out'])
        if not o.exists(): continue
        n+=1
        so=json.loads(o.read_text(encoding='utf-8'))
        if not nn.exists(): nocomp.append((j,'never-ran')); continue
        sn=json.loads(nn.read_text(encoding='utf-8'))
        if sn.get('status')!='completed':
            nocomp.append((j,'failed')); continue
        d=max(abs(sn['raw_metrics'][k]-so['raw_metrics'][k]) for k in KEYS)
        if d<1e-9: ex+=1
        else: mis+=1
    print('%s: 可对照 %d  逐位一致 %d  不符 %d  未复现 %d' % (tag,n,ex,mis,len(nocomp)))
    for j,w in nocomp[:12]: print('      %-44s %-6s %-30s %s' % (j['round'][-42:],j['fold'],j['job'],w))
post=[j for j in jobs if j['round'] not in PRE]
pre =[j for j in jobs if j['round'] in PRE]
stat(post, '【27号13:00之后】')
stat(pre , '【27号13:00之前（顺带跑的）】')

