"""Read-only development-prediction audit; never trains, reads test/confirmation, or exports a candidate."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import sys, json, hashlib
import numpy as np
from scipy.stats import spearmanr, kurtosis
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
N = HERE.parent
REPO = N.parents[1]
RUN = N/'runs/night_01'
DATA = N.parent/'v20y_final_20260926/data'
sys.path.insert(0, str(DATA.parent))
from core import read_train, ALL_FEATURES, TC, metrics

def read(p): return json.loads(p.read_text(encoding='utf8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>1e-12 and np.std(b)>1e-12 else None
def residual_summary(e):
    return dict(mean=float(e.mean()), median=float(np.median(e)), std=float(e.std()),
                quantiles=dict(zip(['p01','p05','p25','p50','p75','p95','p99'],map(float,np.quantile(e,[.01,.05,.25,.5,.75,.95,.99])))),
                excess_kurtosis=float(kurtosis(e)),positive_fraction=float(np.mean(e>0)))

def main():
    protocol=read(RUN/'PROTOCOL.json')
    data=read_train(DATA)
    records=[read(p) for p in (RUN/'jobs').glob('*/result.json')]
    records=[r for r in records if r['status']=='completed' and r['phase']=='development' and r['round']<=5]
    records.sort(key=lambda r:r['outcome']['delta_score'],reverse=True)
    folds=[f for f in protocol['fold_tasks'] if f['fold'].startswith('dev')]
    ys,bs,ids=[],[],[]
    evidence={str(DATA/p):sha(DATA/p) for p in protocol['data_hashes']}
    evidence[str(Path(__file__))]=sha(Path(__file__))
    evidence[str(RUN/'PROTOCOL.json')]=sha(RUN/'PROTOCOL.json')
    for f in folds:
        p=Path(f['path']); assert sha(p)==f['sha256']; evidence[str(p)]=sha(p)
        with np.load(p) as a:
            assert a['valid'].tolist()==f['valid']; ids.extend(a['valid']); bs.append(a['pred'])
            ys.append(data.iloc[a['valid']][['tap_iron','tap_time_len']].to_numpy(float))
    ids=np.asarray(ids); assert len(ids)==len(set(ids.tolist()))
    y,b=np.concatenate(ys),np.concatenate(bs); rel=(y-b)/b; signed=y-b
    features=data.iloc[ids][ALL_FEATURES].to_numpy(float)
    result=dict(scope='Posthoc development-only diagnostic, not a validated candidate or noise-floor proof',
                jobs=len(records),samples=len(ids),baseline=metrics(y,b),baseline_relative_errors={},
                cross_target_error_correlation=corr(rel[:,0],rel[:,1]),
                ranked_jobs=[dict(id=r['id'],proposal_id=r['proposal_id'],seed=r['seed'],delta=r['outcome']['delta_score']) for r in records],
                conditional_features={},selected={},evidence=evidence)
    for j,t in enumerate(('iron','time')):
        result['baseline_relative_errors'][t]=residual_summary(rel[:,j])
        associations=[]
        for k,name in enumerate(ALL_FEATURES):
            # Report correlations and bin boundaries from outer train, never fit a correction to dev labels.
            bins=[]
            for f in folds:
                tr=data.iloc[f['train']][name].to_numpy(float)
                bounds=np.unique(np.quantile(tr,[.25,.5,.75]))
                ix=np.flatnonzero(np.isin(ids,f['valid']))
                categories=np.digitize(features[ix,k],bounds)
                for v in np.unique(categories):
                    ii=ix[categories==v]
                    bins.append(dict(fold=f['fold'],bin=int(v),n=len(ii),mean_relative_error=float(rel[ii,j].mean()),median_relative_error=float(np.median(rel[ii,j])),mean_abs_relative_error=float(np.abs(rel[ii,j]).mean())))
            associations.append(dict(feature=name,spearman=float(spearmanr(features[:,k],rel[:,j]).statistic),bins=bins))
        result['conditional_features'][t]=sorted(associations,key=lambda r:abs(r['spearman']),reverse=True)
    # Existing independent Time networks plus sparse frozen attention: pair same folds, preserve seed labels.
    selected=[r for r in records if r['recipe']['family']=='additive_neural' and r['recipe'].get('teacher_kind','none')=='none' and r['recipe'].get('target_scope')=='time' and (not r['recipe'].get('additive_attention',False) or r['recipe'].get('attention_graph')=='declared_pairs')]
    selected=selected[:10]+[records[0]]
    pred_arrays={}
    for r in selected:
        pp=[]
        rp=RUN/'jobs'/r['id']/'result.json'; evidence[str(rp)]=sha(rp)
        for f in folds:
            p=RUN/'jobs'/r['id']/(f['fold']+'.npz')
            evidence[str(p)]=sha(p)
            with np.load(p) as a:
                assert a['valid'].tolist()==f['valid']; pp.append(a['pred'])
        p=np.concatenate(pp); d=p-b; e=y-p; j=1
        blend=(p+b)/2
        pred_arrays[r['id']]=p
        result['selected'][r['id']]=dict(proposal_id=r['proposal_id'],seed=r['seed'],recipe=r['recipe'],delta=r['outcome']['delta_score'],
            candidate_error_correlation_with_baseline=corr(e[:,j],signed[:,j]),
            relative_error_correlation_with_baseline=corr(e[:,j]/b[:,j],rel[:,j]),
            correction_correlation_with_baseline_error=corr(d[:,j],signed[:,j]),
            correction_rms=float(np.sqrt(np.mean(d[:,j]**2))),baseline_error_rms=float(np.sqrt(np.mean(signed[:,j]**2))),
            fraction_abs_error_improved=float(np.mean(np.abs(e[:,j])<np.abs(signed[:,j]))),
            error_sign_agreement=float(np.mean(np.sign(e[:,j])==np.sign(signed[:,j]))),
            mean_abs_prediction_disagreement_relative=float(np.mean(np.abs(d[:,j])/b[:,j])),
            equal_weight_blend_posthoc_delta=metrics(y,blend)['score']-metrics(y,b)['score'],
            equal_weight_blend_posthoc_fold_deltas=[metrics(y[np.isin(ids,f['valid'])],blend[np.isin(ids,f['valid'])])['score']-metrics(y[np.isin(ids,f['valid'])],b[np.isin(ids,f['valid'])])['score'] for f in folds],
            fold_deltas=[f['delta_score'] for f in r['folds']],
            inner_best_epochs=[f['learner'].get('best_epochs') for f in r['folds']])
    # Same-feature local residual smoothness: dev-label diagnostic only, no predictive model created.
    x=data.iloc[ids][TC].to_numpy(float)
    x=(x-np.median(x,axis=0))/(np.std(x,axis=0)+1e-9)
    nn=NearestNeighbors(n_neighbors=17).fit(x).kneighbors(x,return_distance=False)[:,1:]
    rng=np.random.default_rng(927)
    result['local_residual_smoothness']={}
    for j,t in enumerate(('iron','time')):
        observed=corr(rel[:,j],rel[nn,j].mean(axis=1)); shuffled=[]
        for _ in range(100):
            a=rng.permutation(rel[:,j]); shuffled.append(corr(a,a[nn].mean(axis=1)))
        result['local_residual_smoothness'][t]=dict(feature_space=TC,k=16,observed_correlation=observed,
            permutation_p_two_sided=float((1+sum(abs(v)>=abs(observed) for v in shuffled))/101),
            null_q025_q975=list(map(float,np.quantile(shuffled,[.025,.975]))),
            caveat='Exploratory statistic; uses dev residual labels and is not a trained model or a proof of independence.')
    path=HERE/'RESIDUAL_AUDIT.json'; path.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps({k:result[k] for k in ('jobs','samples','baseline','baseline_relative_errors','cross_target_error_correlation','local_residual_smoothness')},ensure_ascii=False,indent=2))
    print('SELECTED',json.dumps({k:{a:v[a] for a in ('proposal_id','delta','candidate_error_correlation_with_baseline','correction_correlation_with_baseline_error','correction_rms','baseline_error_rms','fraction_abs_error_improved','error_sign_agreement','equal_weight_blend_posthoc_delta','fold_deltas')} for k,v in result['selected'].items()},ensure_ascii=False,indent=2))
    print('FEATURE_TOP',json.dumps({t:[dict(feature=v['feature'],spearman=v['spearman']) for v in vals[:5]] for t,vals in result['conditional_features'].items()},ensure_ascii=False))

if __name__=='__main__': main()
