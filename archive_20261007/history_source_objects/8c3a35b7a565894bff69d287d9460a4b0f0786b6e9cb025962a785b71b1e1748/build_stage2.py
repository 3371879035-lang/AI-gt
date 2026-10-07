import json, shutil
from pathlib import Path
W = Path(r'D:\AI+钢铁\repro_repo\work')
STAGE = Path(r'D:\AI+钢铁\repro_repo\_stage')
PKGS = [
 ('agent_dream_20260927_v3','r16','structural_dream_20260927_r16_conditional'),
 ('agent_dream_20260927_v4','r17','structural_dream_20260927_r17_roots'),
 ('agent_dream_20260927_v4','r18','structural_dream_20260927_r18_local_leaves'),
 ('agent_dream_20260927_v4','r19','structural_dream_20260927_r19_oof_mix'),
 ('agent_dream_20260927_v4','r19b','structural_dream_20260927_r19b_oof_mix'),
 ('agent_dream_20260927_v4','r19b_size','agent_dream_20260927_v4'),
 ('agent_dream_20260927_v5','r20','structural_dream_20260927_r20_mechanisms'),
 ('agent_dream_20260927_v5','r21','structural_dream_20260927_r21_interaction_attention'),
 ('agent_dream_20260927_v6','dev0','structural_dream_20260927_r22_deployment_loss'),
 ('agent_dream_20260927_v6','dev1','structural_dream_20260927_r22_deployment_loss'),
 ('agent_dream_20260927_v7','r23','structural_dream_20260927_r23_relations'),
 ('agent_dream_20260927_v7','r24','structural_dream_20260927_r24_relation_control'),
]
jobs=[]
for pkg, rel, roundname in PKGS:
    src = W/pkg/'evidence'/rel
    if not src.is_dir(): print('SKIP', pkg, rel); continue
    folds = [src] if (src/'BATCH.json').exists() else [d for d in sorted(src.iterdir()) if (d/'BATCH.json').exists()]
    for f in folds:
        sub = f.name if f is not src else rel
        dst = STAGE/roundname
        runs = dst/'runs'/sub
        runs.mkdir(parents=True, exist_ok=True)
        for p in (W/roundname).glob('*.py'):
            if not (dst/p.name).exists(): shutil.copy2(p, dst/p.name)
        for name in ('PLAN.json','PROTOCOL.json','BATCH.json','SELECTED_JOBS.json','FEEDBACK.json','EXECUTION.json','MATCHED.npz','STATE.json'):
            q = f/name
            if q.exists(): shutil.copy2(q, runs/name)
        batch = json.loads((f/'BATCH.json').read_text(encoding='utf-8'))
        (runs/'queue').mkdir(parents=True, exist_ok=True)
        sj = {x['id']: x for x in batch.get('scheduler_jobs') or []}
        for j in batch.get('jobs') or []:
            jp = runs/'queue'/(j['id']+'.json')
            jp.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n', encoding='utf-8')
            if j['id'] in sj:
                cmd=[sj[j['id']]['command'][0]]
                for a in sj[j['id']]['command'][1:]:
                    if a.endswith('research.py'): cmd.append(str(dst/'research.py'))
                    elif a.endswith('.json'): cmd.append(str(jp))
                    else: cmd.append(a)
            else:
                cmd=['D:\\python\\python.exe', str(dst/'research.py'), 'worker', str(jp)]
            jobs.append(dict(round=roundname, fold=sub, job=j['id'], cmd=cmd, cwd=str(dst),
                             out=str(runs/'jobs'/j['id']/'result.json'), orig=str(f/'jobs'/j['id']/'result.json')))
Path(r'D:\AI+钢铁\work\repro\joblist_stage2.json').write_text(json.dumps(jobs,ensure_ascii=False,indent=1),encoding='utf-8')
from collections import Counter
print('stage2 jobs=%d' % len(jobs))
for k,v in sorted(Counter((j['round'],j['fold']) for j in jobs).items()): print('   %-46s %-10s %d' % (k[0],k[1],v))
print('sample cmd:', ' '.join(jobs[0]['cmd'])[:200])
