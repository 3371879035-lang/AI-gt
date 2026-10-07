import json, shutil
from pathlib import Path
W = Path(r'D:\AI+钢铁\repro_repo\work')
STAGE = Path(r'D:\AI+钢铁\repro_repo\_stage')
PKGS = [('agent_dream_20260927_v2','r14/graph','structural_dream_20260927_r14_graph'),
        ('agent_dream_20260927_v2','r15','structural_dream_20260927_r15_topology_transfer')]
jobs=[]
for pkg, rel, roundname in PKGS:
    f = W/pkg/'evidence'/rel
    if not (f/'BATCH.json').exists(): print('SKIP',rel); continue
    sub = f.name
    dst = STAGE/roundname; runs = dst/'runs'/sub
    runs.mkdir(parents=True, exist_ok=True)
    for p in (W/roundname).glob('*.py'):
        if not (dst/p.name).exists(): shutil.copy2(p, dst/p.name)
    for name in ('PLAN.json','PROTOCOL.json','BATCH.json','EXECUTION.json','SELECTED_JOBS.json','MATCHED.npz','STATE.json'):
        q=f/name
        if q.exists(): shutil.copy2(q, runs/name)
    b=json.loads((f/'BATCH.json').read_text(encoding='utf-8'))
    (runs/'queue').mkdir(parents=True, exist_ok=True)
    sj={x['id']:x for x in b.get('scheduler_jobs') or []}
    for j in b.get('jobs') or []:
        jp=runs/'queue'/(j['id']+'.json'); jp.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        if j['id'] in sj:
            cmd=[sj[j['id']]['command'][0]]
            for a in sj[j['id']]['command'][1:]:
                if a.endswith('research.py'): cmd.append(str(dst/'research.py'))
                elif a.endswith('.json'): cmd.append(str(jp))
                else: cmd.append(a)
        else:
            cmd=['D:\\python\\python.exe', str(dst/'research.py'), 'worker', str(jp)]
        jobs.append(dict(round=roundname, fold=sub, job=j['id'], cmd=cmd, cwd=str(dst),
                         out=str(runs/'jobs'/j['id']/'result.json'), orig=''))
Path(r'D:\AI+钢铁\work\repro\joblist_stage3.json').write_text(json.dumps(jobs,ensure_ascii=False,indent=1),encoding='utf-8')
print('stage3 jobs=%d'%len(jobs)); print('sample',' '.join(jobs[0]['cmd'])[:220])
