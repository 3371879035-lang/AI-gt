"""Exploratory full-pipeline OOF diagnosis; no test inputs or label-derived predictor."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from sklearn.neighbors import NearestNeighbors

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
def read(p):return json.loads(Path(p).read_text('utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)
def score(y,p):
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return dict(score=float(100-50*w.sum()),wmape=w.tolist())
def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>1e-12 and np.std(b)>1e-12 else None
def stats(a):
    return dict(n=len(a),mean=float(np.mean(a)),median=float(np.median(a)),
                mae=float(np.mean(np.abs(a))),std=float(np.std(a)),positive=float(np.mean(a>0)))

def check_components(c):
    arrays=[np.asarray(c[k],float) for k in ('v20y','residual','product_260927','product_260928','mdv2','final')]
    shape=arrays[0].shape
    if len(shape)!=2 or shape[1]!=2 or any(a.shape!=shape or not np.isfinite(a).all() or (a<=0).any() for a in arrays):
        raise ValueError('Invalid component arrays')
    v,r,p,q,m,f=arrays
    expected=v.copy();expected[:,1]=.75*v[:,1]+.25*r[:,1]
    final=expected.copy();final[:,1]=.5*expected[:,1]+.25*p[:,1]+.25*q[:,1]
    if not np.allclose(expected,m,rtol=0,atol=1e-9) or not np.allclose(final,f,rtol=0,atol=1e-9):
        raise ValueError('Component mixture differs from deployed recipe')

def support(fit,query):
    """Fit statistics and nearest neighbours only on this OOF model's fitting rows."""
    fit,query=np.asarray(fit,float),np.asarray(query,float)
    if fit.ndim!=2 or query.ndim!=2 or fit.shape[1]!=query.shape[1] or not np.isfinite(fit).all() or not np.isfinite(query).all():
        raise ValueError('Invalid support input')
    loc=np.median(fit,axis=0);scale=np.quantile(fit,.75,axis=0)-np.quantile(fit,.25,axis=0)
    scale=np.where(scale>1e-8,scale,1.)
    z=(query-loc)/scale
    nn=NearestNeighbors(n_neighbors=min(5,len(fit))).fit((fit-loc)/scale)
    distance=nn.kneighbors(z,return_distance=True)[0]
    return dict(nearest_distance=distance[:,0],five_neighbor_distance=distance.mean(1),
                outside_inner99=np.mean((query<np.quantile(fit,.01,axis=0))|(query>np.quantile(fit,.99,axis=0)),axis=1),
                robust_radius=np.sqrt(np.mean(z*z,axis=1)))

def oof_support(x,jobs):
    seen=np.zeros(len(x),int);out={}
    for j in jobs:
        tr=np.asarray(j['fit_idx'],int);va=np.asarray(j['query_idx'],int)
        if len(set(tr)&set(va)) or len(set(tr))!=len(tr) or len(set(va))!=len(va) or not len(tr) or not len(va):
            raise ValueError('Invalid OOF partition')
        if min(tr.min(),va.min())<0 or max(tr.max(),va.max())>=len(x):raise ValueError('Invalid row')
        seen[va]+=1
        for k,v in support(x[tr],x[va]).items():
            out.setdefault(k,np.full(len(x),np.nan))[va]=v
    if not np.all(seen==1):raise ValueError('Missing/duplicate OOF coverage')
    return out

def summarize(x,y,c,names,s):
    check_components(c);pred=c['final'];r=y-pred;rm=y[:,1]-c['mdv2'][:,1]
    product=.5*(c['product_260927'][:,1]+c['product_260928'][:,1]);rp=y[:,1]-product
    product_full=pred.copy();product_full[:,1]=product
    result=dict(n=len(y),scores={k:score(y,c[k]) for k in ('v20y','mdv2','final')},
      product_time_with_fixed_iron_score=score(y,product_full),
      residuals={n:stats(r[:,i]) for i,n in enumerate(('iron','time'))},
      cross_target_error_correlation=corr(r[:,0],r[:,1]),
      mdv2_product_time_error_correlation=corr(rm,rp),
      time_component_same_error_sign=float(np.mean(rm*rp>0)),
      product_seed_disagreement=stats(c['product_260927'][:,1]-c['product_260928'][:,1]),
      supports={},conditional_residuals=[])
    for k,v in s.items():
        ranks=np.argsort(np.argsort(v,kind='stable'),kind='stable');group=np.minimum(3,4*ranks//len(v))
        result['supports'][k]=dict(quantiles=np.quantile(v,[0,.25,.5,.75,1]).tolist(),
          corr_absolute_error=[corr(v,np.abs(r[:,i])) for i in range(2)],
          quartiles=[dict(n=int(np.sum(group==g)),wmape=score(y[group==g],pred[group==g])['wmape']) for g in range(4)])
    for i,name in enumerate(names):
        if len(np.unique(x[:,i]))<2:continue
        cuts=np.unique(np.quantile(x[:,i],[.25,.5,.75]))
        group=np.searchsorted(cuts,x[:,i],side='right')
        cells=[]
        for g in np.unique(group):
            mask=group==g
            if np.sum(mask)<25:continue
            cells.append(dict(bin=int(g),n=int(np.sum(mask)),
              median_residual=np.median(r[mask],axis=0).tolist(),
              mean_residual=np.mean(r[mask],axis=0).tolist(),
              normalized_median=(np.median(r[mask],axis=0)/np.mean(y,axis=0)).tolist()))
        if len(cells)>1:
            result['conditional_residuals'].append(dict(feature=name,cuts=cuts.tolist(),cells=cells,
              normalized_range=np.ptp([c['normalized_median'] for c in cells],axis=0).tolist()))
    for i,name in enumerate(('iron','time')):
        a=np.abs(r[:,i]);ids=np.argsort(a)[-max(1,len(a)//10):]
        result[name+'_top_decile_error_share']=float(a[ids].sum()/a.sum())
    return result

def main():
    sys.path.insert(0,str(REPO/'work/v20y_final_20260926'));import core
    sys.path.insert(0,str(HERE));import pipeline_oof
    cache=HERE/'pipeline_cache';p=read(cache/'PROTOCOL.json')
    data=core.read_train(REPO/'work/v20y_final_20260926/data');names=list(core.ALL_FEATURES)
    report=dict(scope='Training-only complete-pipeline cross-fit diagnosis. Historically reused and overlapping outer folds; not independent confirmation. OOF fitting uses fewer rows than deployment. Conditional patterns are descriptive hypothesis generation, not validated predictors.',
      official_score_used=False,test_data_used=False,folds={},source_sha256={})
    sources=[Path(__file__),cache/'PROTOCOL.json',REPO/'work/v20y_final_20260926/core.py']
    for fold,rows in p['folds'].items():
        pack=cache/'packs'/f'{fold}.npz';sources.append(pack)
        c,receipt=pipeline_oof.load_pack(REPO,fold)
        sources.append(pack.with_suffix('.json'))
        if not np.array_equal(c['outer_rows'],rows):raise ValueError('Pack row order differs')
        d=data.iloc[rows];x=d[names].to_numpy(float);y=d[['tap_iron','tap_time_len']].to_numpy(float)
        jobs=[j for j in p['jobs'] if j['fold']==fold]
        report['folds'][fold]=summarize(x,y,c,names,oof_support(x,jobs))
    report['source_sha256']={str(f.relative_to(REPO)):sha(f) for f in sources}
    save(HERE/'PIPELINE_DIAGNOSIS.json',report)
    compact={fold:{k:v for k,v in d.items() if k not in ('supports','conditional_residuals')} for fold,d in report['folds'].items()}
    print(json.dumps(compact,ensure_ascii=False,indent=2))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(10,7))
    for row,(fold,rows) in enumerate(p['folds'].items()):
        with np.load(cache/'packs'/f'{fold}.npz',allow_pickle=False) as z:pr=z['final'].copy();md=z['mdv2'].copy();prod=z['product_mean'].copy()
        y=data.iloc[rows][['tap_iron','tap_time_len']].to_numpy(float);r=(y-pr)/np.mean(y,axis=0)
        ax[row,0].scatter(r[:,0],r[:,1],s=3,alpha=.3);ax[row,0].set(title=fold+' final residuals',xlabel='Iron normalized error',ylabel='Time normalized error')
        ax[row,1].scatter(y[:,1]-md[:,1],y[:,1]-prod[:,1],s=3,alpha=.3);ax[row,1].set(title=fold+' component residuals',xlabel='MDV2 Time error',ylabel='Product Time error')
    fig.tight_layout();fig.savefig(HERE/'PIPELINE_RESIDUALS.png',dpi=140);plt.close(fig)

if __name__=='__main__':main()
