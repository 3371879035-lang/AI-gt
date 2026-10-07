from __future__ import annotations
from core import *
from candidates import *
import argparse,concurrent.futures,time,joblib,traceback
ROOT=Path(__file__).resolve().parents[1]

def inner_oof(D, dest, seed):
    cache=dest/'inner_oof.npz'
    if cache.exists():return dict(np.load(cache))
    result={k:np.full((len(D),2),np.nan) for k in ['V3','V7A']};trace=[]
    for t,v in make_folds(len(D),3,seed):
        m=Anchor(seeds=[42]).fit(D.iloc[t]);p=m.predict_all(D.iloc[v])
        for k in result:result[k][v]=p[k]
        trace.append({'train_ids':D.iloc[t].sample_id.tolist(),'validation_ids':D.iloc[v].sample_id.tolist()})
    (dest/'inner_oof_trace.json').write_text(json.dumps(trace))
    np.savez_compressed(cache,**result);return result

def work(args):
    fold,stage,branch,spec_list=args;start=time.monotonic()
    dest=ROOT/'results'/stage/f'fold{fold}';anchor=joblib.load(dest/'anchor.joblib');data=np.load(dest/'anchors.npz')
    D=read_train(ROOT/'data');tr=data['tr'];va=data['va'];train=D.iloc[tr].reset_index(drop=True);valid=D.iloc[va].reset_index(drop=True)
    base={k:data[k] for k in ['V3','V6','V7A']};y=data['y'];anchor_score=metrics(y,base['V7A'])['score']
    inner=inner_oof(train,dest,2026092881+fold) if branch=='stack' else None
    rows=[];preds={};errors=[]
    for spec in spec_list:
        ts=time.monotonic()
        try:
            if spec['name']=='latent_I_c0.35':
                # Avoid retraining the identical incumbent latent model.
                raw=2*base['V7A'][:,0]-base['V3'][:,0];candidate=None
            else:
                candidate=Candidate(spec,anchor).fit(train,inner);raw=candidate.raw(valid,base)
            for w in spec.get('weights',[spec.get('weight',.5)]):
                name=f"{spec['name']}__w{w:g}"
                if candidate is None:
                    p=base['V7A'].copy();p[:,0]=(1-w)*base['V3'][:,0]+w*raw
                else:
                    p=base['V7A'].copy()
                    if spec['family']=='latent' and spec['target']==0:p[:,0]=(1-w)*base['V3'][:,0]+w*raw
                    elif spec['target']=='both':p=(1-w)*p+w*raw
                    else:p[:,spec['target']]=(1-w)*p[:,spec['target']]+w*raw
                m=metrics(y,p);rows.append(dict(stage=stage,fold=fold,branch=branch,candidate=name,gain=m['score']-anchor_score,seconds=time.monotonic()-ts,**m));preds[name]=p
        except Exception as e:
            errors.append({'spec':spec,'exception':repr(e),'traceback':traceback.format_exc()})
    pd.DataFrame(rows).to_csv(dest/f'{branch}_metrics.csv',index=False)
    np.savez_compressed(dest/f'{branch}_predictions.npz',**preds)
    (dest/f'{branch}_errors.json').write_text(json.dumps(errors,indent=2))
    return dict(stage=stage,fold=fold,branch=branch,recipes=len(spec_list),scores=len(rows),errors=len(errors),seconds=time.monotonic()-start,pid=os.getpid())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',default='screen');p.add_argument('--workers',type=int,default=4);p.add_argument('--config',default='docs/candidates_frozen.json');a=p.parse_args()
    cfg=ROOT/a.config
    if not cfg.exists():raise RuntimeError('Freeze candidate config BEFORE looking at results')
    spec_list=json.loads(cfg.read_text())
    branches={'latent':[],'joint':[],'smooth':[],'stack':[]}
    for s in spec_list:
        b=s['family'] if s['family'] in ['latent','joint','smooth'] else 'stack';branches[b].append(s)
    logs=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        futures=[ex.submit(work,(fold,a.stage,branch,li)) for fold in range(5) for branch,li in branches.items() if li]
        for f in concurrent.futures.as_completed(futures):
            r=f.result();logs.append(r);print(json.dumps(r),flush=True)
    (ROOT/'results'/a.stage/'candidate_execution.json').write_text(json.dumps(logs,indent=2))
