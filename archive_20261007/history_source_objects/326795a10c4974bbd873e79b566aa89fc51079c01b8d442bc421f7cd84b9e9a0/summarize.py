"""Matched dual and target-isolated comparisons from verified prediction arrays."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
STAGES={'r17':'structural_dream_20260927_r17_roots','r18':'structural_dream_20260927_r18_local_leaves'}
MODES={'r17':['tree_separate','tree_shared','inverse_linear','inverse_quadratic'],
       'r18':['constant_control','local_slopes']}

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def metric(y,p):
    if y.shape!=p.shape or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Invalid prediction')
    w=np.abs(y-p).sum(0)/y.sum(0)
    return dict(score=float(100-50*w.sum()),wmape_iron=float(w[0]),wmape_time=float(w[1]))
def replace(base,raw,scope):
    a=base.copy()
    if scope=='joint':return raw.copy()
    col=0 if scope=='iron' else 1;a[:,col]=raw[:,col];return a
def strong(base,raw):
    a=base.copy();a[:,1]=.5*base[:,1]+.5*raw[:,1];return a

def main(round_):
    exe=read(HERE/'runs'/round_/'EXECUTION.json')
    if exe['status']!='completed':raise ValueError('Execution incomplete')
    for path,h in exe['input_sha256'].items():
        if sha(REPO/path)!=h:raise ValueError('Frozen input changed: '+path)
    sys.path.insert(0,str(WORK/'v20y_final_20260926'));import core
    d=core.read_train(WORK/'v20y_final_20260926/data')
    ys=[];pool={};rows=[];details={};receipts={};histpool=[];basepool=[];seedpool={};seedbase={};controls_exact=True
    for fold in ('dev0','dev1'):
        run=WORK/STAGES[round_]/'runs'/fold;p=read(run/'PROTOCOL.json');b=read(run/'BATCH.json')
        y=d.iloc[p['fold']['valid']][['tap_iron','tap_time_len']].to_numpy(float);ys.append(y)
        a=np.load(p['fold']['path'])
        if a['train'].tolist()!=p['fold']['train'] or a['valid'].tolist()!=p['fold']['valid']:raise ValueError('MDV2 cache rows differ')
        mdv2=a['pred'];raw={}
        def load_result(folder,expected=None):
            z=read(folder/'result.json');a=np.load(folder/'prediction.npz')
            if z['status']!='completed' or sha(folder/'prediction.npz')!=z['prediction_sha256']:raise ValueError('Invalid result')
            if expected is not None and z['proposal']!=expected:raise ValueError('Frozen proposal mismatch')
            if a['train'].tolist()!=p['fold']['train'] or a['valid'].tolist()!=p['fold']['valid']:raise ValueError('Historical/candidate row mismatch')
            receipts[str((folder/'prediction.npz').relative_to(REPO))]=sha(folder/'prediction.npz')
            return a['raw'].copy(),z
        for job in b['jobs']:
            folder=run/'jobs'/job['id'];pred,z=load_result(folder,job);raw[job['id']]=pred
            details[f'{fold}/{job["id"]}']=dict(seconds=z['seconds'],train=z.get('fitted_training_metrics'),
                validation=z['raw_metrics'],learner=z['learner'])
            dst=HERE/'evidence'/round_/fold/'jobs'/job['id']/'result.json'
            dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(folder/'result.json',dst)
        base=strong(mdv2,np.mean([raw[f'champion_expert_{s}'] for s in (260927,260928)],0));basepool.append(base)
        historical=[]
        old=WORK/'structural_dream_20260927_r08_honest/runs'/fold
        op=read(old/'PROTOCOL.json')
        for fname in ('train_samples.csv','train_features.csv'):
            key=f'work/v20y_final_20260926/data/{fname}'
            if op['inputs'][key]!=p['inputs'][key]:raise ValueError('Historical training data differs')
        for seed in (260927,260928):
            main,_=load_result(old/'jobs'/f'champion_expert_{seed}')
            paired,_=load_result(old/'jobs'/f'R08_paired_attention_s{seed}')
            pairmain,_=load_result(old/'jobs'/f'R08_main_only_s{seed}')
            if not np.array_equal(main,raw[f'champion_expert_{seed}']):raise ValueError('Fresh Product differs from same-seed history')
            v=main.copy();v[:,1]+=paired[:,1]-pairmain[:,1];historical.append(v)
            if round_=='r18':
                parent,_=load_result(WORK/STAGES['r17']/'runs'/fold/'jobs'/f'tree_separate_{seed}')
                if not np.array_equal(parent,raw[f'constant_control_{seed}']):raise ValueError('R18 parent replay not exact')
            seedbase.setdefault(seed,[]).append(strong(mdv2,main))
        hist=strong(mdv2,np.mean(historical,0));histpool.append(hist)
        ms={}
        for mode in MODES[round_]:
            seeds=[260927] if mode.startswith('inverse') else [260927,260928]
            pred=np.mean([raw[f'{mode}_{s}'] for s in seeds],0)
            pool.setdefault(mode,[]).append(pred)
            ms[mode]={scope:metric(y,replace(base,pred,scope)) for scope in ('joint','iron','time')}
            for seed in seeds:
                seedpool.setdefault((mode,seed),[]).append(raw[f'{mode}_{seed}'])
        rows.append(dict(fold=fold,baseline=metric(y,base),historical_R09=metric(y,hist),metrics=ms))
        for name in ('PROTOCOL.json','BATCH.json','FEEDBACK.json'):
            if not (run/name).exists():raise ValueError('Generate completed feedback first')
            write(HERE/'evidence'/round_/fold/name,read(run/name))
    y=np.concatenate(ys);base=np.concatenate(basepool);bm=metric(y,base)
    pooled={}
    for mode,parts in pool.items():
        pred=np.concatenate(parts);ms={s:metric(y,replace(base,pred,s)) for s in ('joint','iron','time')}
        pooled[mode]=dict(metrics=ms,deltas={s:m['score']-bm['score'] for s,m in ms.items()})
    per_seed=[]
    for (mode,seed),parts in seedpool.items():
        reference=np.concatenate(seedbase[seed]);pred=np.concatenate(parts);score=metric(y,reference)['score']
        per_seed.append(dict(mode=mode,seed=seed,deltas={s:metric(y,replace(reference,pred,s))['score']-score for s in ('joint','iron','time')}))
    samples=sum([read(p) for p in (HERE/'runs'/round_/'scheduler/resource_samples').glob('*.json')],[])
    resources=dict(peak_active=max(len(v['active']) for v in samples),min_available_gib=min(v['resources']['available_gib'] for v in samples))
    report=dict(round=round_,rows=rows,pooled_baseline=bm,pooled_historical_R09=metric(y,np.concatenate(histpool)),
        pooled=pooled,per_seed=per_seed,resources=resources,details=details,verified_prediction_sha256=receipts,
        parent_replay_exact=True if round_=='r18' else None,Product_replay_exact=True,
        limitations='Two historically reused development folds, not independent confirmation. R09 comparison is this two-fold subset, not its old three-fold score. No official reward.')
    write(HERE/f'{round_.upper()}_RESULTS.json',report)
    for name in ('PLAN.json','EXECUTION.json'):write(HERE/'evidence'/round_/name,read(HERE/'runs'/round_/name))
    print(json.dumps({k:report[k] for k in ('round','pooled_baseline','pooled_historical_R09','pooled','resources')},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('round',choices=list(STAGES));main(parser.parse_args().round)
