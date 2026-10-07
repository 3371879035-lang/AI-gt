import json, shutil
from pathlib import Path
STAGE = Path(r'D:\AI+钢铁\repro_repo\_stage')
MOVE = {'structural_dream_20260927_r14_graph':'graph','structural_dream_20260927_r15_topology_transfer':'r15'}
for rnd, old in MOVE.items():
    src = STAGE/rnd/'runs'/old; dst = STAGE/rnd/'runs'/'dev0'
    if src.exists() and not dst.exists():
        src.rename(dst); print('moved', rnd, old, '->dev0')
jobs=json.loads(Path(r'D:\AI+钢铁\work\repro\joblist_stage3.json').read_text(encoding='utf-8'))
for j in jobs:
    j['cmd']=[a.replace('\\runs\\'+MOVE[j['round']]+'\\','\\runs\\dev0\\') for a in j['cmd']]
    j['out']=j['out'].replace('\\runs\\'+MOVE[j['round']]+'\\','\\runs\\dev0\\')
    j['fold']='dev0'
Path(r'D:\AI+钢铁\work\repro\joblist_stage3.json').write_text(json.dumps(jobs,ensure_ascii=False,indent=1),encoding='utf-8')
print('joblist fixed, sample:', ' '.join(jobs[0]['cmd'])[-90:])
