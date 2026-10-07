"""Recompute a comparable historical development ledger, without training.

Official scores and historical confirmation rows never enter this calculation.
This is a bounded R04--R11 audit, not a claim about the whole repository frontier.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent;WORK=HERE.parent;REPO=WORK.parent
FOLDS=('dev0','dev1','dev2');SEEDS=(260927,260928)
FAMILIES=['r04','r04_complement','r05_interaction','r05_objective','r05_stopping',
          'r06_exact','r07_crossfit','r08_honest','r10b_smooth','r11_logsmooth']
def base(name):return WORK/('structural_dream_20260927_'+name)
def read(p):return json.loads(Path(p).read_text('utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
def metric(y,p):
    assert y.shape==p.shape and np.isfinite(p).all() and (p>0).all()
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(score=float(100-50*w.sum()),wmape_iron=float(w[0]),wmape_time=float(w[1]),n=len(y))

def main():
    sys.path.insert(0,str(WORK/'v20y_final_20260926'));import core
    data=core.read_train(WORK/'v20y_final_20260926/data')
    truth=data[['tap_iron','tap_time_len']].to_numpy(float)
    templates={f:read(base('r11_logsmooth')/'runs'/f/'PROTOCOL.json') for f in FOLDS}
    indices=[i for f in FOLDS for i in templates[f]['fold']['valid']]
    assert len(indices)==len(set(indices))==2065
    y=truth[indices];receipts={};raw_cache={};md={}
    datahashes={p.relative_to(REPO).as_posix():sha(p) for p in (WORK/'v20y_final_20260926/data').glob('train_*.csv')}
    for f,t in templates.items():
        p=Path(t['fold']['path']);assert sha(p)==t['fold']['sha256']
        with np.load(p) as z:md[f]=z['pred'].copy()
    def job(folder,fold,ident):
        key=(folder,fold,ident)
        if key in raw_cache:return raw_cache[key]
        root=base(folder)/'runs'/fold;p=read(root/'PROTOCOL.json');t=templates[fold]
        assert p['fold']['train']==t['fold']['train'] and p['fold']['valid']==t['fold']['valid']
        assert p['fold']['sha256']==t['fold']['sha256']
        for path,h in datahashes.items():assert p['inputs'][path]==h
        file=root/'jobs'/ident/'prediction.npz';r=read(file.with_name('result.json'))
        assert r['status']=='completed' and sha(file)==r['prediction_sha256']
        with np.load(file) as z:
            assert z['train'].tolist()==p['fold']['train'] and z['valid'].tolist()==p['fold']['valid']
            value=z['raw'].copy()
        receipts[file.relative_to(REPO).as_posix()]=dict(sha256=sha(file),completed_at=r['completed_at'])
        raw_cache[key]=(value,r)
        return raw_cache[key]
    def deploy(fold,raw):
        p=md[fold].copy();p[:,1]=.5*p[:,1]+.5*raw[:,1];return p
    def combine(raws):return np.concatenate([deploy(f,np.mean(raws[f],axis=0)) for f in FOLDS])
    baseline={f:[job('r04',f,'champion_expert_'+str(s))[0] for s in SEEDS] for f in FOLDS}
    reference=metric(y,combine(baseline));rows=[]
    for family in FAMILIES:
        pooled=read(base(family)/'POOLED_REVIEW.json')
        groups={}
        for fold in FOLDS:
            for s in SEEDS:
                np.testing.assert_array_equal(job(family,fold,'champion_expert_'+str(s))[0],baseline[fold][SEEDS.index(s)])
            batch=read(base(family)/'runs'/fold/'BATCH.json')
            for j in batch['jobs']:
                if j['kind']=='reference':continue
                assert j['recipe']['target_scope']=='time' and j['seed'] in SEEDS
                name=j['id'].rsplit('_s',1)[0]
                group=groups.setdefault(name,dict(raws={},times=[],controls=set()))
                a,r=job(family,fold,j['id']);group['raws'].setdefault(fold,[]).append(a)
                group['times'].append(r['completed_at']);group['controls'].add(j['mechanism_control'].rsplit('_s',1)[0])
        for name,g in groups.items():
            assert all(len(g['raws'][f])==2 for f in FOLDS) and len(g['controls'])==1
            m=metric(y,combine(g['raws']))
            old=next(r for r in pooled['rows'] if r['id']==name+'_two_seed')['metrics']
            assert abs(m['score']-old['score'])<1e-10
            rows.append(dict(id=family+'/'+name,round=family,recipe=name,seeds=list(SEEDS),metrics=m,
                control_id=family+'/'+next(iter(g['controls'])),available_at=max(g['times']),
                local_reference_delta=m['score']-reference['score'],source_report=(base(family)/'POOLED_REVIEW.json').relative_to(REPO).as_posix()))
    # Frozen R09 formula; each correction remains attached to its own trained main.
    old_transfer={};new_transfer={};new_control={};old_times=[];new_times=[]
    for fold in FOLDS:
        old_transfer[fold]=[];new_transfer[fold]=[];new_control[fold]=[]
        for seed in SEEDS:
            main,rm=job('r08_honest',fold,'champion_expert_'+str(seed))
            paired,rp=job('r08_honest',fold,'R08_paired_attention_s'+str(seed))
            pairmain,rc=job('r08_honest',fold,'R08_main_only_s'+str(seed))
            p=main.copy();p[:,1]=main[:,1]+paired[:,1]-pairmain[:,1]
            old_transfer[fold].append(p);old_times.extend([rm['completed_at'],rp['completed_at'],rc['completed_at']])
        for seed in (260929,260930):
            p,r=job('r09_verify',fold,'R09_fixed_transfer_s'+str(seed));new_transfer[fold].append(p);new_times.append(r['completed_at'])
            p,r=job('r09_verify',fold,'R09_control_s'+str(seed));new_control[fold].append(p)
    m=metric(y,combine(old_transfer));old=read(WORK/'feedback_dream_20260927/TRANSFER_RESULT.json')
    assert abs(m['score']-old['metrics']['score'])<1e-10
    rows.append(dict(id='r09/fixed_transfer_original_pair',round='r09',recipe='fixed_transfer',seeds=list(SEEDS),metrics=m,
        control_id='ProductAugmented_reference',proposal_at=read(WORK/'feedback_dream_20260927/ROUND03_DECISION.json')['created_at'],
        local_reference_delta=m['score']-reference['score'],source_report='work/feedback_dream_20260927/TRANSFER_RESULT.json',
        note='Fixed composition evaluated on cached models; no new training'))
    extra=[];report=read(base('r09_verify')/'POOLED_REVIEW.json')
    for key,seeds,control,candidate in [
        ('new_seed_pair',[260929,260930],new_control,new_transfer),
        ('all_four',[260927,260928,260929,260930],
         {f:baseline[f]+new_control[f] for f in FOLDS},{f:old_transfer[f]+new_transfer[f] for f in FOLDS})]:
        cm=metric(y,combine(control));pm=metric(y,combine(candidate))
        assert abs(cm['score']-report['metrics']['control_'+key]['score'])<1e-10
        assert abs(pm['score']-report['metrics']['fixed_transfer_'+key]['score'])<1e-10
        extra.append(dict(cohort=key,seeds=seeds,control=cm,candidate=pm,matched_delta=pm['score']-cm['score'],
            note='Same historical development rows; separate seed cohort; do not attribute difference against two-seed models only to structure'))
    lookup={r['id']:r['metrics']['score'] for r in rows};lookup['ProductAugmented_reference']=reference['score']
    historical_best=reference['score'];best_id='ProductAugmented_reference'
    stages=['r04','r04_complement','r05_interaction','r05_objective','r05_stopping','r06_exact',
            'r07_crossfit','r08_honest','r09','r10b_smooth','r11_logsmooth']
    for stage in stages:
        batch=[r for r in rows if r['round']==stage]
        for r in batch:
            r['matched_control_delta']=r['metrics']['score']-lookup[r['control_id']]
            r['best_prior_in_audited_window']=dict(id=best_id,score=historical_best)
            r['best_prior_delta']=r['metrics']['score']-historical_best
        winner=max(batch,key=lambda r:r['metrics']['score'])
        if winner['metrics']['score']>historical_best:historical_best=winner['metrics']['score'];best_id=winner['id']
    best=max(rows,key=lambda r:r['metrics']['score'])
    newest=next(r for r in rows if r['id']=='r11_logsmooth/tensor_target')
    write(HERE/'LEDGER.json',dict(scope='R04--R11 completed paired development recipes plus the frozen R09 composition; not all repository history',
        sample_count=2065,data_hashes=datahashes,folds={f:dict(train=templates[f]['fold']['train'],valid=templates[f]['fold']['valid']) for f in FOLDS},
        deployment='Iron fixed MDV2; Time=.5 MDV2+.5 mean expert predictions',main_seed_cohort=list(SEEDS),
        reference=reference,rows=rows,separate_seed_cohorts=extra,
        prior_comparison_semantics='Earlier recorded experiment stages only; not within-batch completion order and not a search-policy replay',
        audited_two_seed_best=dict(id=best['id'],metrics=best['metrics']),
        latest_vs_audited_two_seed_best=newest['metrics']['score']-best['metrics']['score'],
        confirmation_rows_included=False,official_scores_read_or_used=False,training_jobs=0,
        predicted_files_verified=len(receipts),limitation='Repeated historical development, selected candidates and multiple comparisons; no fresh holdout or guaranteed official improvement'))
    write(HERE/'PREDICTION_RECEIPTS.json',receipts)
    print(json.dumps(dict(recipes=len(rows),verified_prediction_files=len(receipts),two_seed_best=best['id'],
        two_seed_score=best['metrics']['score'],latest_score=newest['metrics']['score'],
        latest_vs_history=newest['metrics']['score']-best['metrics']['score'],other_cohorts=extra),indent=2))

if __name__=='__main__':main()
