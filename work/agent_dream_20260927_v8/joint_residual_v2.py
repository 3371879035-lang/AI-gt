"""Rank-one/full-rank smooth correction of complete deployed OOF residuals.

Existing residual family, new two-target final-pipeline representation. Alpha,
knots and deployment weights are fixed; no validation labels or model selection.
"""
from __future__ import annotations
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer

HERE=Path(__file__).resolve().parent
ALPHA=100.
KNOTS=4
POSITIVE_FLOOR=1e-8


def require(ok,message):
    if not ok:raise ValueError(message)


def _pipeline():
    name='_v8_joint_v2_pipeline'
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,HERE/'pipeline_oof.py')
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return sys.modules[name]


def authenticated_pack(repo,fold,x,y,names):
    """Verify cached predictions using only supplied fit labels, never a loader.

    checked_protocol reads source/input bytes to hash them, not target arrays.
    Job fits and pack assembly are rechecked against the supplied training frame.
    """
    p=_pipeline();root=p.home(repo);protocol,ph=p.checked_protocol(repo,root)
    require(fold in ('dev0','dev1') and fold in protocol['folds'],'Unknown development fold')
    require(protocol['train_only'] is True and protocol['evaluation_inputs'] is False,'Non-training cache forbidden')
    seal=p.read(root/'ASSEMBLED.json');base=root/'packs'/fold;meta=p.read(base.with_suffix('.json'))
    require(seal['protocol_sha256']==ph and p.sha(base.with_suffix('.json'))==seal['packs'][fold]
        and meta['protocol_sha256']==ph and meta['fold']==fold and meta['train_only'] is True
        and p.sha(base.with_suffix('.npz'))==meta['prediction_sha256'],'Pack identity/hash mismatch')
    require(p.sha(root/'MDV2_COMPARISON.json')==seal['comparison_sha256']==meta['comparison_sha256']
        and p.read(root/'MDV2_COMPARISON.json')['passed'] and meta['mdv2_time_comparison']['passed'],'Failed baseline comparison')
    with np.load(base.with_suffix('.npz'),allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    require({k:p.ahash(v) for k,v in arrays.items()}==meta['array_sha256'],'Pack array hash mismatch')
    require(np.array_equal(arrays['outer_rows'],protocol['folds'][fold]),'Pack row identity mismatch')
    frame=pd.DataFrame(x,columns=names);frame.insert(0,'sample_id',arrays['sample_ids'].astype(str))
    frame[p.TARGETS]=y
    identity=p.identity(frame,names)
    require(identity==meta['identity']==protocol['identities'][fold],'Supplied training identity mismatch')
    expected=p.compose({k:arrays[k] for k in p.RAW_COMPONENTS},len(x))
    require(set(arrays)==set(expected)|{'outer_rows','sample_ids','subfold'}
        and all(np.array_equal(arrays[k],v) for k,v in expected.items()),'Pack composition mismatch')
    jobs=[j for j in protocol['jobs'] if j['fold']==fold]
    receipts={r['id']:r for r in meta['jobs']}
    require(len(receipts)==len(meta['jobs'])==len(jobs) and set(receipts)=={j['id'] for j in jobs},'Job receipt coverage mismatch')
    seen=np.zeros(len(x),int)
    for job in jobs:
        out=root/'jobs'/job['id'];receipt=receipts[job['id']]
        require(p.sha(out/'result.json')==receipt['result_sha256']
            and p.sha(out/'prediction.npz')==receipt['prediction_sha256'],'Job receipt hash mismatch')
        record=p.read(out/'result.json')
        require(record['status']=='completed' and record['protocol_sha256']==ph
            and record['job']==dict(job,protocol_sha256=ph)
            and record['prediction_sha256']==receipt['prediction_sha256']
            and record['source_pre_sha256']==record['source_post_sha256']==protocol['source_and_input_sha256'],'Job source receipt mismatch')
        tr=np.asarray(job['fit_idx'],int);q=np.asarray(job['query_idx'],int)
        require(not set(tr)&set(q) and len(set(q))==len(q),'Job row isolation mismatch')
        seen[q]+=1
        require(p.identity(frame.iloc[tr],names)==record['fit_identity']
            and p.digest(frame.iloc[q].sample_id.astype(str).tolist())==record['query_rows_sha256']
            and p.ahash(x[q])==record['query_x_sha256'],'Job supplied training identity mismatch')
        with np.load(out/'prediction.npz',allow_pickle=False) as z:values={k:z[k] for k in z.files}
        require({k:p.ahash(v) for k,v in values.items()}==record['array_sha256'],'Job array hash mismatch')
        sub=int(job['id'].rsplit('_',1)[1])
        expected_job=p.compose({k:values[k] for k in p.RAW_COMPONENTS},len(q))
        expected_job.update(query_idx=q,outer_rows=arrays['outer_rows'][q],sample_ids=arrays['sample_ids'][q],subfold=np.full(len(q),sub,dtype=np.int64))
        require(set(values)==set(expected_job) and all(np.array_equal(values[k],v) for k,v in expected_job.items()),'Job row metadata mismatch')
        require(all(np.array_equal(arrays[k][q],values[k]) for k in p.COMPONENTS)
            and np.array_equal(arrays['subfold'][q],values['subfold']),'Pack/job prediction alignment mismatch')
    require(np.all(seen==1),'Incomplete OOF coverage')
    p.checked_protocol(repo,root)
    return arrays,frame,protocol,dict(pack_sha256=meta['prediction_sha256'],metadata_sha256=p.sha(base.with_suffix('.json')),protocol_sha256=ph)


def fit_basis(x,names):
    """Training-only linear plus low-complexity additive cubic spline basis."""
    loc=x.mean(0);scale=x.std(0);scale=np.where(scale>1e-12,scale,1.)
    z=(x-loc)/scale
    continuous=[i for i in range(x.shape[1]) if len(np.unique(x[:,i]))>2]
    spline=None
    columns=[z]
    if continuous:
        spline=SplineTransformer(n_knots=KNOTS,degree=3,knots='quantile',include_bias=False,extrapolation='linear')
        columns.append(spline.fit_transform(z[:,continuous]))
    raw=np.column_stack(columns);center=raw.mean(0);spread=raw.std(0);spread=np.where(spread>1e-12,spread,1.)
    state=dict(loc=loc,scale=scale,continuous=continuous,spline=spline,center=center,spread=spread)
    description=dict(linear_features=list(names),spline_features=[names[i] for i in continuous],
        n_knots=KNOTS,degree=3,knots='training_quantiles',extrapolation='linear',columns=raw.shape[1],
        input_mean=loc.tolist(),input_scale=scale.tolist(),basis_mean=center.tolist(),basis_scale=spread.tolist(),
        spline_knots=[b.t.tolist() for b in spline.bsplines_] if spline is not None else [])
    return (raw-center)/spread,state,description


def transform_basis(x,state):
    z=(x-state['loc'])/state['scale'];columns=[z]
    if state['spline'] is not None:columns.append(state['spline'].transform(z[:,state['continuous']]))
    return (np.column_stack(columns)-state['center'])/state['spread']


def fit_correction(basis,residual,rank):
    """Ridge fit followed by rank-r fitted-response covariance projection.

    Full rank is ordinary independent-output ridge with identical basis/alpha.
    Rank one couples outputs through a common response direction. This is a
    fixed ridge reduced-rank variant, not a newly named model family.
    """
    require(type(rank) is int and rank in (1,2),'Correction rank must be 1 or 2')
    basis=np.asarray(basis,float);residual=np.asarray(residual,float)
    require(basis.ndim==2 and residual.shape==(len(basis),2)
        and np.isfinite(basis).all() and np.isfinite(residual).all(),'Invalid correction arrays')
    design=np.column_stack([np.ones(len(basis)),basis])
    penalty=np.eye(design.shape[1])*ALPHA;penalty[0,0]=0.
    full=np.linalg.solve(design.T@design+penalty,design.T@residual)
    fitted=design@full;centered=fitted-fitted.mean(0)
    eigenvalues,directions=np.linalg.eigh(centered.T@centered/max(1,len(centered)-1))
    projection=np.eye(2) if rank==2 else directions[:,-1:]@directions[:,-1:].T
    coef=full@projection
    return dict(coef=coef,eigenvalues=eigenvalues,projection=projection)


def fit_predict(recipe,x,y,xquery,seed=260927,feature_names=None):
    """Return full final Nx2 predictions plus inspectable train/base metadata."""
    x,y,xquery=(np.asarray(a,float) for a in (x,y,xquery))
    names=list(feature_names or [])
    require(x.ndim==2 and y.shape==(len(x),2) and xquery.ndim==2 and xquery.shape[1]==x.shape[1]
        and len(names)==x.shape[1] and len(set(names))==len(names),'Invalid model shapes/features')
    require(all(np.isfinite(a).all() for a in (x,y,xquery)) and (y>0).all(),'Nonfinite inputs or nonpositive fit labels')
    require(recipe.get('rank') in (1,2) and recipe.get('alpha',ALPHA)==ALPHA
        and recipe.get('n_knots',KNOTS)==KNOTS,'Fixed rank/alpha/knots contract required')
    rank=recipe['rank'];repo=Path(recipe.get('repo',HERE.parents[1])).resolve();fold=recipe['fold']
    arrays,frame,protocol,receipt=authenticated_pack(repo,fold,x,y,names)
    scale=y.mean(0);residual=(y-arrays['final'])/scale
    basis,state,description=fit_basis(x,names)
    model=fit_correction(basis,residual,rank)
    query_basis=transform_basis(xquery,state)
    train_correction=np.c_[np.ones(len(x)),basis]@model['coef']*scale
    query_correction=np.c_[np.ones(len(xquery)),query_basis]@model['coef']*scale
    # Match the historical evaluation query batch exactly. A second identical
    # pipeline fit supplies training diagnostics; never concatenate query batches.
    p=_pipeline();query_frame=pd.DataFrame(xquery,columns=names)
    raw_query=p.deployed_components(repo,frame,query_frame,names,protocol['recipes'])
    base_query=p.compose(raw_query,len(xquery))['final'].copy()
    train_frame=pd.DataFrame(x,columns=names)
    raw_train=p.deployed_components(repo,frame,train_frame,names,protocol['recipes'])
    base_train=p.compose(raw_train,len(x))['final'].copy()
    train_before=base_train+train_correction;query_before=base_query+query_correction
    train_pred=np.maximum(POSITIVE_FLOOR,train_before);pred=np.maximum(POSITIVE_FLOOR,query_before)
    require(np.isfinite(train_pred).all() and np.isfinite(pred).all(),'Nonfinite corrected predictions')
    p.checked_protocol(repo,p.home(repo))
    meta=dict(train_predictions=train_pred,base_eval_predictions=base_query,base_train_predictions=base_train,
        actual_fit_count=9,actual_fit_count_is_lower_bound=True,
        fit_count_basis='8 top-level composite component fits (2 separate complete pipelines, each V20Y,residual,2 Product) + 1 joint ridge; internal constituent fits not enumerated',
        inner_curve=None,rank=rank,alpha=ALPHA,n_knots=KNOTS,seed=seed,
        deterministic_correction=True,complete_pipeline_seeds_fixed=True,
        coefficients=model['coef'].tolist(),output_projection=model['projection'].tolist(),
        fitted_response_covariance_eigenvalues=model['eigenvalues'].tolist(),
        normalization_mean=scale.tolist(),basis=description,cache_receipt=receipt,
        correction_train_mean=np.mean(train_correction,axis=0).tolist(),
        correction_train_abs_mean=np.mean(np.abs(train_correction),axis=0).tolist(),
        correction_eval_abs_mean=np.mean(np.abs(query_correction),axis=0).tolist(),
        positive_floor=POSITIVE_FLOOR,clipped_train_entries=int((train_before<POSITIVE_FLOOR).sum()),
        clipped_eval_entries=int((query_before<POSITIVE_FLOOR).sum()),
        limitation='Existing residual family; shared-output representation trial. OOF residual loss is descriptive, not independent validation.')
    return pred,meta
