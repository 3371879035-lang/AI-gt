"""Fixed, panel-contained residual witnesses; diagnostic only, never a worker model.

Parent nuisance F excludes the entire original OOF block H. Each probe trains
and evaluates solely inside H. Do not pool training targets between H blocks:
parent fits for other H blocks may contain the probe evaluation labels.
"""
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import hashlib, json, pathlib, time, warnings
import numpy as np
import scipy, sklearn
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits, threadpool_info

ROOT=pathlib.Path(r'D:\AI+钢铁2\research\20261003_until11')
OUT=pathlib.Path(__file__).resolve().parent
PROTOCOL=dict(original_panels=3,probe_folds=3,split_seed=1701,tree_seed=211,
              trees=64,max_depth=3,min_samples_leaf=20,max_features=1.0,
              linear_LAD_slope_penalty=.05,permutation_seed=481,
              bootstrap_seed=731,bootstrap_replicates=2000,
              no_selection=True,no_hyperparameter_scan=True)

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def ih(a):return hashlib.sha256(np.asarray(a,dtype=np.int64).tobytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text('utf-8-sig'))
def index_checks(obj,allowed,path='detail'):
    checks=[]
    if isinstance(obj,dict):
        for key,v in obj.items():
            if isinstance(v,list) and v and 'idx' in key and all(isinstance(z,int) for z in v):
                assert set(v)<=allowed,(path,key,len(set(v)-allowed))
                checks.append(dict(path=path+'.'+key,rows=len(v),hash=ih(v)))
            else:checks+=index_checks(v,allowed,path+'.'+key)
    elif isinstance(obj,list):
        for i,v in enumerate(obj):checks+=index_checks(v,allowed,path+f'[{i}]')
    return checks

def preprocess_fit(x,names):
    cat=names.index('spout_no');num=[i for i in range(len(names)) if i!=cat]
    center=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0)
    center=np.where(np.isfinite(center),center,0.)
    f=np.where(np.isfinite(x),x,center);scale=np.maximum(f.std(0),1e-6)
    levels=np.unique(f[:,cat])
    def transform(a):
        a=np.where(np.isfinite(a),a,center)
        c=np.column_stack([a[:,cat]==v for v in levels])
        return np.c_[np.clip((a[:,num]-center[num])/scale[num],-8,8),c,~c.any(1)]
    return transform,dict(center=center.tolist(),scale=scale.tolist(),nominal_levels=levels.tolist())

def lad(x,r):
    n,d=x.shape;D=sparse.csr_matrix(np.c_[np.ones(n),x]);I=sparse.eye(n,format='csr');Z=sparse.csr_matrix((n,d))
    S=sparse.csr_matrix(np.c_[np.zeros(d),np.eye(d)]);Q=sparse.csr_matrix((d,n));J=sparse.eye(d,format='csr')
    A=sparse.vstack([sparse.hstack([D,-I,Z]),sparse.hstack([-D,-I,Z]),
                     sparse.hstack([S,Q,-J]),sparse.hstack([-S,Q,-J])],format='csr')
    b=np.r_[r,-r,np.zeros(2*d)]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
        z=linprog(np.r_[np.zeros(d+1),np.full(n,1/n),np.full(d,PROTOCOL['linear_LAD_slope_penalty'])],
                  A_ub=A,b_ub=b,bounds=[(None,None)]*(d+1)+[(0,None)]*(n+d),method='highs',options={'threads':1})
    assert z.success,z.message
    return z.x[:d+1],dict(objective=float(z.fun),iterations=z.nit,max_constraint_violation=float(max(0,np.max(A@z.x-b))))

def tree_fit(x,r):
    m=ExtraTreesRegressor(n_estimators=PROTOCOL['trees'],criterion='absolute_error',
       max_depth=PROTOCOL['max_depth'],min_samples_leaf=PROTOCOL['min_samples_leaf'],
       max_features=PROTOCOL['max_features'],random_state=PROTOCOL['tree_seed'],n_jobs=1)
    m.fit(x,r);return m

def tree_readouts(m,xtrain,r,xquery):
    # All readouts use the SAME learned split graph: median, mean, sign, MAD.
    train=m.apply(xtrain);query=m.apply(xquery);out=np.zeros((len(xquery),4))
    for j in range(train.shape[1]):
        for node in np.unique(query[:,j]):
            v=r[train[:,j]==node];assert len(v)>0
            median=float(np.median(v));z=[median,float(v.mean()),float((v>0).mean()),float(np.median(abs(v-median)))]
            out[query[:,j]==node]+=z
    return out/train.shape[1]

def stats(r,pred):
    mae=float(abs(r-pred).mean());return dict(MAE=mae,gain_against_zero=float(abs(r).mean()-mae),
      MSE=float(np.square(r-pred).mean()),prediction_std=float(np.std(pred)))
def auc(y,p):return float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None
def correlation(a,b):
    return float(spearmanr(a,b).statistic) if np.std(a)>1e-12 and np.std(b)>1e-12 else None

def bootstrap_within_panels(gain,panels):
    # Descriptive uncertainty only: parent fits overlap, folds overlap in rows.
    rng=np.random.default_rng(PROTOCOL['bootstrap_seed']);values=[]
    groups=[np.flatnonzero(panels==p) for p in np.unique(panels)]
    for _ in range(PROTOCOL['bootstrap_replicates']):
        sampled=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        values.append(float(gain[sampled].mean()))
    return np.quantile(values,[.025,.5,.975]).tolist()

def main():
    start=time.perf_counter();report=dict(status='FIT_CONTAINED_DIAGNOSTIC_COMPLETE',protocol=PROTOCOL,
      source_sha256=sha(__file__),source_file=str(pathlib.Path(__file__)),
      dataset_sha256=sha(ROOT/'data/dataset.npz'),libraries=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
      target_boundary='Only y[selection_train_idx, Time] is indexed. No selection-valid/outer/query labels or official receipts.',
      parent_boundary='For each original OOF panel H, fixed parent/calibration fit F is wholly disjoint from H. Probe CV only within H, never pooled across panels.',
      currentfit_honesty_limit='Nuisance excluded H from training/calibration; archived recipe/seed choice is inherited, not claimed prospectively independent of all historical development feedback.',
      folds=[],readout_interpretation='Average leaf medians is a nonlinear witness, not an exact mixture median or a newly proposed architecture.')
    diagpath=ROOT/'line_parent_audit/honest_information/HONEST_INFORMATION_DIAGNOSTIC.json';diag=read(diagpath)
    report['component_replay_evidence']=dict(path=str(diagpath),sha256=sha(diagpath))
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as data:
        names=data['names'].tolist();X=data['X']
        for fold in ('dev0','dev1'):
            mp=ROOT/f'data/parents_w07/{fold}/metadata.json';pp=mp.parent/'predictions.npz';meta=read(mp)
            assert meta['official_score'] is None and not meta['full_training_weights_used']
            assert sha(pp)==meta['prediction_sha256']
            with np.load(pp,allow_pickle=False) as parent:
                A=parent['selection_train_idx'].copy();base=parent['selection_train_oof'][:,1].copy()
            # Never index any target outside A; preserve A ordering.
            truth=data['y'][A,1].copy();lookup={int(a):i for i,a in enumerate(A)}
            cp=ROOT/f'line_parent_audit/honest_information/{fold}_selection_fit_components.npz'
            with np.load(cp,allow_pickle=False) as comp:
                assert str(comp['fit_hash'])==ih(A)
                replay=np.exp(comp['oof_log_members'])@comp['coefficients']+comp['oof_fixed']
                assert abs(replay-base).max()<1e-8
                assert np.array_equal(comp['truth'],truth)
            r=truth-base;preds={k:np.empty(len(A)) for k in ('constant','linear_LAD','nonlinear_median','same_partition_mean','permuted_null','sign','conditional_abs_residual','absolute_constant')}
            pid=np.full(len(A),-1);seen=np.zeros(len(A),int);traces=[];panels=[]
            for pi,t in enumerate([t for t in meta['fit_trace'] if t['stage'].startswith('selection_train_oof/')]):
                H=t['eval_idx'];F=t['fit_idx'];assert not set(F)&set(H) and set(F)|set(H)==set(A)
                nested=index_checks(t['detail'],set(F));assert nested
                replaytrace=next(q for q in diag['teacher_checks'] if q['fold']==fold and q['stage']=='selection' and q['teacher_stage']==t['stage'])
                assert replaytrace['fit_hash']==ih(F) and replaytrace['replay_eval_hash']==ih(H) and replaytrace['query_row_exclusion']
                # Weight bindings are copied as provenance; do not run a teacher on query.
                assert all(sha(q['weight_path'])==q['weight_sha256'] for q in replaytrace['members'])
                loc=np.array([lookup[int(h)] for h in H]);pid[loc]=pi
                for ci,(train,test) in enumerate(KFold(3,shuffle=True,random_state=PROTOCOL['split_seed']).split(loc)):
                    ti,ei=loc[train],loc[test];assert not set(ti)&set(ei)
                    tf,prep=preprocess_fit(X[A[ti]],names);xf=tf(X[A[ti]]);xe=tf(X[A[ei]]);rt=r[ti]
                    beta,lp=lad(xf,rt);model=tree_fit(xf,rt);values=tree_readouts(model,xf,rt,xe)
                    shuffled=np.random.default_rng(PROTOCOL['permutation_seed']+ci).permutation(rt);null=tree_fit(xf,shuffled)
                    absolute=tree_fit(xf,abs(rt))
                    mapping=dict(constant=np.full(len(ei),np.median(rt)),linear_LAD=np.c_[np.ones(len(ei)),xe]@beta,
                      nonlinear_median=values[:,0],same_partition_mean=values[:,1],permuted_null=null.predict(xe),
                      sign=values[:,2],conditional_abs_residual=absolute.predict(xe),absolute_constant=np.full(len(ei),np.median(abs(rt))))
                    for k,v in mapping.items():preds[k][ei]=v
                    seen[ei]+=1
                    traces.append(dict(panel=pi,cv_fold=ci,prior_fit_rows=len(F),prior_fit_hash=ih(F),
                      probe_train_rows=len(ti),probe_eval_rows=len(ei),probe_train_hash=ih(A[ti]),probe_eval_hash=ih(A[ei]),
                      scaler_fit_rows_hash=ih(A[ti]),probe_train_eval_disjoint=True,prior_fit_excludes_entire_probe_panel=True,
                      linear_solver=lp,tree_actual_nodes=[int(e.tree_.node_count) for e in model.estimators_],
                      fit_mae=dict(constant=float(abs(rt-np.median(rt)).mean()),linear=float(abs(rt-np.c_[np.ones(len(rt)),xf]@beta).mean()),nonlinear=float(abs(rt-model.predict(xf)).mean())),
                      evaluation={k:stats(r[ei],mapping[k]) for k in ('constant','linear_LAD','nonlinear_median','same_partition_mean','permuted_null')}))
                panels.append(dict(panel=pi,rows=len(H),prior_fit_rows=len(F),prior_fit_hash=ih(F),panel_hash=ih(H),
                   checked_nested_label_boundaries=len(nested),nested_label_boundary_hashes=nested,prior_replay_bindings=replaytrace,
                   baseline_MAE=float(abs(r[loc]).mean()),evaluation={k:stats(r[loc],preds[k][loc]) for k in ('constant','linear_LAD','nonlinear_median','same_partition_mean','permuted_null')},
                   sign_AUC=auc(r[loc]>0,preds['sign'][loc]),conditional_abs_residual_rank_correlation=correlation(abs(r[loc]),preds['conditional_abs_residual'][loc])))
            assert (seen==1).all() and (pid>=0).all()
            comparisons={}
            for control in ('zero','constant','linear_LAD','same_partition_mean','permuted_null'):
                c=np.zeros(len(A)) if control=='zero' else preds[control]
                g=abs(r-c)-abs(r-preds['nonlinear_median'])
                comparisons[control]=dict(MAE_gain=float(g.mean()),descriptive_row_bootstrap_95=bootstrap_within_panels(g,pid),positive_original_panels=int(sum(g[pid==p].mean()>0 for p in range(3))))
            scalegain=abs(abs(r)-preds['absolute_constant'])-abs(abs(r)-preds['conditional_abs_residual'])
            arraypath=OUT/f'{fold}_currentfit_diagnostic_arrays.npz'
            np.savez_compressed(arraypath,fit_idx=A,truth=truth,baseline=base,residual=r,panel=pid,**preds)
            report['folds'].append(dict(fold=fold,selection_fit_rows=len(A),selection_fit_hash=ih(A),
              parent_metadata_sha256=sha(mp),parent_prediction_sha256=sha(pp),component_sha256=sha(cp),
              baseline_MAE=float(abs(r).mean()),evaluation={k:stats(r,preds[k]) for k in ('constant','linear_LAD','nonlinear_median','same_partition_mean','permuted_null')},
              nonlinear_against_controls=comparisons,sign_AUC=auc(r>0,preds['sign']),
              conditional_absolute_error=dict(MAE_gain_against_scalar=float(scalegain.mean()),descriptive_row_bootstrap_95=bootstrap_within_panels(scalegain,pid),
                 rank_correlation=correlation(abs(r),preds['conditional_abs_residual']),positive_original_panels=int(sum(scalegain[pid==p].mean()>0 for p in range(3))),
                 means_noise_magnitude_only_not_improvable_conditional_Time_median=True),
              panels=panels,cv_traces=traces,array_path=str(arraypath),array_sha256=sha(arraypath)))
    report['uncertainty_limits']=['At most six original panels, not six independent datasets. Development folds overlap; parent fits overlap.',
      'Each nonlinear probe has only 244-245 residual-training rows. Failure rules out this fixed low-complexity witness at this budget, not all nonlinear models or physical signal.',
      'Descriptive bootstrap conditions on learned predictors; not a confirmatory statistical p-value or correction for historical hypothesis selection.',
      'Median-vs-mean readouts share exact split graphs; the forest partition itself is optimized with median loss, so objective comparison is asymmetric.',
      'Only residual correctability relative to inherited parent is tested; no claim of irreducible noise or sensor-caused mechanisms.']
    report['threadpools']=threadpool_info();report['seconds']=time.perf_counter()-start
    p=OUT/'FIT_CONTAINED_SIGNAL_DIAGNOSTIC.json';p.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps({'status':report['status'],'seconds':report['seconds'],'folds':[{k:f[k] for k in ('fold','baseline_MAE','evaluation','nonlinear_against_controls','sign_AUC','conditional_absolute_error')} for f in report['folds']]},ensure_ascii=False))

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
