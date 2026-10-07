"""Matched local scores; no official-score arithmetic or fold/seed cherry-picking."""
import json
import hashlib
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def metric(y,p):
    w=np.abs(y-p).sum(0)/y.sum(0);return dict(score=float(100-50*w.sum()),wmape_iron=float(w[0]),wmape_time=float(w[1]))
def deploy(base,raw):
    a=base.copy();a[:,1]=.5*base[:,1]+.5*raw[:,1];return a
def main():
    exe=read(HERE/'runs/r16/EXECUTION.json')
    if exe['status']!='completed':raise ValueError('Wait for all frozen jobs')
    for p,h in exe['input_sha256'].items():
        if sha(REPO/p)!=h:raise ValueError('Frozen input changed')
    sys.path.insert(0,str(WORK/'v20y_final_20260926'));import core
    data=core.read_train(WORK/'v20y_final_20260926/data')
    details={};rows=[];pool={};ys=[];hashes={}
    for fold in ('dev0','dev1'):
        run=WORK/'structural_dream_20260927_r16_conditional/runs'/fold;p=read(run/'PROTOCOL.json');b=read(run/'BATCH.json')
        y=data.iloc[p['fold']['valid']][['tap_iron','tap_time_len']].to_numpy(float);ys.append(y)
        with np.load(p['fold']['path']) as a:
            assert a['train'].tolist()==p['fold']['train'] and a['valid'].tolist()==p['fold']['valid'];base=a['pred'].copy()
        raw={}
        for j in b['jobs']:
            out=run/'jobs'/j['id'];z=read(out/'result.json')
            if z['status']!='completed' or z['proposal']!=j or z['prediction_sha256']!=sha(out/'prediction.npz'):raise ValueError('Invalid result')
            a=np.load(out/'prediction.npz')
            if a['train'].tolist()!=p['fold']['train'] or a['valid'].tolist()!=p['fold']['valid']:raise ValueError('Row mismatch')
            raw[j['id']]=a['raw'];hashes[str((out/'result.json').relative_to(REPO))]=sha(out/'result.json')
            if j['kind']=='reference':continue
            m=z['learner']
            details[f'{fold}/{j["id"]}']=dict(selected_epochs=m['selected_epochs'],inner=m['inner'],
                final_curve=m['curve'],trainable_parameters=m['trainable_parameters'],seconds=z['seconds'],
                active_target=z['active_target_diagnostics'],state=m['fitted_state_sha256'])
        for s in (260927,260928):
            if not np.array_equal(raw[f'control_{s}'],raw[f'champion_expert_{s}']):raise ValueError('Control does not exactly reproduce Product')
        for seed in (260927,260928,'mean'):
            ms={}
            for mode in ('control','softplus','spout_offset','spout_channels'):
                r=np.mean([raw[f'{mode}_{s}'] for s in (260927,260928)],0) if seed=='mean' else raw[f'{mode}_{seed}']
                prediction=deploy(base,r);ms[mode]=metric(y,prediction)
                pool.setdefault((mode,str(seed)),[]).append(prediction)
            rows.append(dict(fold=fold,seed=seed,metrics=ms,deltas={k:v['score']-ms['control']['score'] for k,v in ms.items()},
                channels_minus_offset=ms['spout_channels']['score']-ms['spout_offset']['score']))
        for name in ('PROTOCOL.json','BATCH.json'):write(HERE/'evidence/r16'/fold/name,read(run/name))
    pooled=[]
    for seed in (260927,260928,'mean'):
        ms={k:metric(np.concatenate(ys),np.concatenate(pool[k,str(seed)])) for k in ('control','softplus','spout_offset','spout_channels')}
        pooled.append(dict(seed=seed,metrics=ms,deltas={k:v['score']-ms['control']['score'] for k,v in ms.items()},
            channels_minus_offset=ms['spout_channels']['score']-ms['spout_offset']['score']))
    samples=sum([read(p) for p in (HERE/'runs/r16/scheduler/resource_samples').glob('*.json')],[])
    res=dict(peak_active=max(len(v['active']) for v in samples),min_available_gib=min(v['resources']['available_gib'] for v in samples))
    report=dict(rows=rows,pooled=pooled,details=details,resources=res,input_result_sha256=hashes,
        control_exact=True,scope='Both folds were frozen before results. Reused development data, not fresh confirmation; no official-score reward.')
    write(HERE/'R16_RESULTS.json',report)
    for name in ('PLAN.json','EXECUTION.json'):write(HERE/'evidence/r16'/name,read(HERE/'runs/r16'/name))
    print(json.dumps(dict(rows=rows,pooled=pooled,resources=res),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
