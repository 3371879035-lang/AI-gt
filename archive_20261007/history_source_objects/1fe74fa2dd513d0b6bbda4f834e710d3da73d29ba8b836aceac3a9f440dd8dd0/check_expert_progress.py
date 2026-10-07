from pathlib import Path
import json,time
import numpy as np
ROOT=Path(__file__).resolve().parent
p=json.loads((ROOT/'paths.json').read_text(encoding='utf-8-sig'))
time_dir=Path(p['package'])/'AIC-2026-53177580-模型文件'/'time'
keys=json.loads((time_dir/'expert_keys.json').read_text(encoding='utf-8'))
with np.load(time_dir/'experts_full_time.npz') as z:ref=z['pool']
checked=[]
for i,k in enumerate(keys):
    f=ROOT/'full_work'/'experts'/('%s_%s_%s.npy'%tuple(k))
    if f.exists():
        x=np.load(f,allow_pickle=False)
        checked.append({'name':f.name,'exact':bool(np.array_equal(x,ref[i])),'max_abs_delta':float(np.abs(x-ref[i]).max())})
for s in range(500001,500041):
    f=ROOT/'full_work'/'experts'/('poolT_base_%d.npy'%s)
    if f.exists():
        x=np.load(f,allow_pickle=False);y=np.load(time_dir/'poolT'/('t_%d.npy'%s))
        checked.append({'name':f.name,'exact':bool(np.array_equal(x,y)),'max_abs_delta':float(np.abs(x-y).max())})
record={'time':time.time(),'checked':len(checked),'total_expected':181,'exact_count':sum(r['exact'] for r in checked),
 'max_abs_delta':max([r['max_abs_delta'] for r in checked] or [None]),'rows':checked,'partial_not_completion':len(checked)<181}
(ROOT/'evidence'/'partial_expert_comparison.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in record.items() if k!='rows'},ensure_ascii=False))
