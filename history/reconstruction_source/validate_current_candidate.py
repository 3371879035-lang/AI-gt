"""Actual six-partition CV of the retained C17 reconstruction candidate."""
import runtime
from runtime import X,Y,CTX,D,BASE
from rng_state_recovery import training_only
from rebuilt_modules import GroupedLattice
from layout_curvature import LayoutCurvature
from check_identified_formula import FormulaCubic
from setup16 import fold_indices
from pathlib import Path
from joblib import Parallel,delayed
import argparse,json,joblib,time,warnings
import numpy as np
import pandas as pd

SEEDS=[20261031,42,20261101]
ROOT=Path('D:/AI钢铁/C17_rebuild/identified_seed170104_20261102')
CACHE=Path('D:/AI钢铁/reference/round17_research_checkpoint/cache')

def metrics(actual,prediction):
    w=np.abs(prediction-actual).sum(0)/actual.sum(0)
    return dict(score=float(max(0,100-50*w.sum())),iron_wmape=float(w[0]),time_wmape=float(w[1]),
                iron_mae_tonnes=float(abs(prediction[:,0]-actual[:,0]).mean()),
                time_mae_minutes=float(abs(prediction[:,1]-actual[:,1]).mean()))

def one(n,seed,k,out):
    training_only();started=time.time()
    cachefile=CACHE/f'{n}_{seed}_{k}.joblib'
    info=json.loads(cachefile.with_suffix('.json').read_text('utf-8'))
    assert info['inner_seed']==20261031
    cached=joblib.load(cachefile);tr,va=fold_indices(n,seed,len(Y))[k]
    assert np.array_equal(tr,cached['tr']) and np.array_equal(va,cached['va'])
    assert len(np.intersect1d(tr,va))==0
    base=cached['model'];assert type(base).__name__=='Round16Regressor'
    x,y,xv=X.iloc[tr],Y[tr],X.iloc[va]
    p16=base.predict(x);p16v=base.predict(xv)
    p8=base.base.base.r12.base.base.predict(x)
    ref=base.base.time;iron=base.base.iron
    settings=json.loads((ROOT/'all_module_settings.json').read_text('utf-8'))
    formula=json.loads((ROOT/'formula_absolute_refit/training.json').read_text('utf-8'))['formula_settings']
    with warnings.catch_warnings(record=True) as caught:
        group=GroupedLattice(**settings['group']).fit(x,y,CTX,ref)
        config=dict(settings['curvature']);config.pop('family')
        curvature=LayoutCurvature(**config).fit(x,y,CTX,iron,p8,ref)
        residual=np.log(y[:,1]/p16[:,1])
        cubic=FormulaCubic(seed=170104,layout='native_response_time_iron',**formula).fit(x,residual,ref,iron)
        standard=FormulaCubic(seed=170104,layout='native_response_time_iron').fit(x,residual,ref,iron)
    g=group.predict(xv)-ref.predict(xv);h=curvature.predict(xv)
    p=p16v*np.exp(np.c_[.57*g-3*h,1.5*g-.5*cubic.predict(xv)])
    ps=p16v*np.exp(np.c_[.57*g-3*h,1.5*g-.5*standard.predict(xv)])
    historical=np.load(BASE/f'validation/fold_{n}_{seed}_{k}.npz')
    assert np.array_equal(va,historical['validation_indices'])
    directory=out/f'{n}_{seed}_{k}';directory.mkdir()
    np.savez_compressed(directory/'predictions.npz',train_indices=tr,validation_indices=va,
                        actual=Y[va],r16=p16v,candidate=p,standard_formula=ps,
                        historical_r16=historical['candidate'])
    joblib.dump(dict(group=group,curvature=curvature,cubic=cubic,standard_cubic=standard),
                directory/'corrections.joblib',compress=3)
    record=dict(folds=n,seed=seed,fold=k,seconds=time.time()-started,
        training_rows=len(tr),validation_rows=len(va),r16_cache=str(cachefile),
        r16_refitted=False,r17_modules_refitted=3,additional_standard_cubic_refits=1,
        train_validation_overlap=0,inner_seed=info['inner_seed'],
        original_csv_read=False,recovered_directions_used=False,
        candidate=metrics(Y[va],p),standard_formula=metrics(Y[va],ps),r16=metrics(Y[va],p16v),
        current_r16_vs_historical_max=np.max(abs(p16v-historical['candidate']),axis=0).tolist(),
        current_r16_vs_cached_max=np.max(abs(p16v-cached['pva']),axis=0).tolist(),
        optimizer_diagnostics=cubic.diagnostics,warnings=[str(v.message) for v in caught])
    (directory/'metrics.json').write_text(json.dumps(record,indent=2),'utf-8')
    print(json.dumps(dict(folds=n,seed=seed,fold=k,score=record['candidate']['score'],
                         standard_score=record['standard_formula']['score'],seconds=record['seconds'])),flush=True)
    return record

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--jobs',type=int,default=3);args=parser.parse_args()
    out=args.output;out.mkdir();started=time.time()
    from validate_current_candidate import one
    records=Parallel(n_jobs=args.jobs)(delayed(one)(n,s,k,out) for n in [3,5] for s in SEEDS for k in range(n))
    historical=json.loads((ROOT.parent/'overnight_20261102/user_records/round17_validation_metrics.json').read_text('utf-8'))
    partitions=[];arrays={'actual':Y,'sample_id':D.sample_id.to_numpy()}
    for n in [3,5]:
        for seed in SEEDS:
            names=['candidate','standard_formula','r16','historical_r16']
            pred={name:np.zeros_like(Y) for name in names};counts=np.zeros(len(Y),int)
            for k in range(n):
                data=np.load(out/f'{n}_{seed}_{k}/predictions.npz');va=data['validation_indices']
                assert np.array_equal(data['actual'],Y[va])
                for name in names:pred[name][va]=data[name]
                counts[va]+=1
            assert np.all(counts==1)
            old=next(row for row in historical['partitions'] if row['folds']==n and row['seed']==seed)
            row=dict(folds=n,seed=seed,**{name:metrics(Y,value) for name,value in pred.items()},historical_r17=old['candidate'])
            row['candidate_minus_historical_r17']=row['candidate']['score']-old['candidate']['score']
            row['candidate_minus_standard_formula']=row['candidate']['score']-row['standard_formula']['score']
            partitions.append(row)
            for name,value in pred.items():arrays[f'{n}fold_{seed}_{name}']=value
            pd.DataFrame(dict(sample_id=D.sample_id,actual_iron=Y[:,0],actual_time=Y[:,1],
                predicted_iron=pred['candidate'][:,0],predicted_time=pred['candidate'][:,1])).to_csv(
                    out/f'oof_{n}_{seed}.csv',index=False,float_format='%.12f')
    means={}
    for n in [3,5]:
        rows=[r for r in partitions if r['folds']==n]
        means[str(n)]={name:float(np.mean([r[name]['score'] for r in rows])) for name in ['candidate','standard_formula','r16','historical_r16','historical_r17']}
        means[str(n)]['candidate_minus_historical_r17']=means[str(n)]['candidate']-means[str(n)]['historical_r17']
        means[str(n)]['candidate_minus_standard_formula']=means[str(n)]['candidate']-means[str(n)]['standard_formula']
    np.savez_compressed(out/'all_oof.npz',**arrays)
    report=dict(version='formula_absolute_refit_actual_cross_validation',seconds=time.time()-started,
        seeds=SEEDS,outer_folds=24,mean_scores=means,partitions=partitions,folds=records,
        protocol='Refit all three R17 modules on each outer-training subset. Reuse fold-trained R16 caches with disjoint validation indices. Pooled OOF WMAPE per seed; average three seed scores.',
        historical_r16_drift_measured=True,test_reference_csv_used_in_fits=False,recovered_directions_used=False,
        caveat='Historical R16 fold caches were unavailable; surviving locally reconstructed fold R16 caches are used. Original scalar R17 scores are comparison records, not newly reproduced historical predictions.')
    (out/'validation_metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf-8')
    print('COMPLETE '+json.dumps(dict(seconds=report['seconds'],means=means),ensure_ascii=False),flush=True)
