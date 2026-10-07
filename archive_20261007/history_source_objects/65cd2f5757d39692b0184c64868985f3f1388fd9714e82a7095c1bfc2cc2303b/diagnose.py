"""Fixed-design conditional deletion on lawful1468FIT; no query targets/model updates."""
from pathlib import Path
import os,sys,json,hashlib,pickle,datetime,time
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
OUT=Path(__file__).resolve().parent
PROBE=OUT.parent/'gpu_concept_probe'
sys.path.insert(0,str(PROBE/'source'))

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def summary(x):
    import numpy as np
    x=np.asarray(x,dtype=float)
    return dict(min=float(x.min()),mean=float(x.mean()),p50=float(np.quantile(x,.5)),p90=float(np.quantile(x,.9)),p99=float(np.quantile(x,.99)),max=float(x.max()),mean_abs=float(abs(x).mean()))

def main():
    start=time.perf_counter()
    receipt=json.loads((PROBE/'ACTUAL_FIT_PREPARATION.json').read_text(encoding='utf-8'))
    for n in ['source_geometry.py','concept_geometry.py']:
        assert sha(PROBE/'source'/n)==receipt['source_sha256'][n],n
    for n in ['FIT.pt','geometry.pkl']:
        assert sha(PROBE/'private_packets'/n)==receipt['artifacts'][n]['sha256'],n
    assert not (OUT/'RESULT.json').exists(),'Do not overwrite diagnostic'
    # Label-blind fixed positions frozen before opening any target packet.
    plan=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
       scope='repeat_f0_inner',fit_rows=1468,explicit_delete_indices=[0,734,1467],
       explicit_index_rule='fixed0,n//2,n-1 from publicly recorded FIT rowcount; not chosen by labels/leverage/results',
       design='savedFIT scaler/knots/penalty/column layout held fixed; unpenalized intercept re-solved jointly',
       equation='beta_minus_i=beta-A_inverse_z_i*(y_i-yhat_i)/(1-h_ii); no n-1 penalty rescaling',
       metrics='physical both targets under same fullFIT denominator, not independent validation',
       query_labels_read=False,outer_labels_read=False,test_labels_read=False,new_optimization_updates=0,
       source_sha256={n:sha(PROBE/'source'/n) for n in ['source_geometry.py','concept_geometry.py']},
       artifact_sha256={n:sha(PROBE/'private_packets'/n) for n in ['FIT.pt','geometry.pkl']},
       numerical_contract={'min_1_minus_h':1e-8,'fullfit_prediction_match_log_abs':1e-8,'explicit_deleted_prediction_log_abs':2e-7,'explicit_deleted_block_abs':2e-6})
    dump(OUT/'PLAN.json',plan)
    import numpy as np,pandas as pd,torch
    from scipy.linalg import cho_factor,cho_solve,eigvalsh
    from concept_geometry import GeometryConcepts,FEATURES,feature_frame
    from source_geometry import UC,V16_TIME_COLS,V16_TIME_PAIRS
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    f=torch.load(PROBE/'private_packets/FIT.pt',map_location='cpu',weights_only=False)
    assert set(f)=={'schema','scope','ids','concepts','category','targets','statistics'} and f['scope']=='repeat_f0_inner'
    ids=list(map(str,f['ids'])); assert len(ids)==len(set(ids))==1468
    geom=pickle.loads((PROBE/'private_packets/geometry.pkl').read_bytes())
    assert list(map(str,geom.fit_ids))==ids
    feature=Path(receipt['official_features']); assert sha(feature)==receipt['official_features_sha256']
    frame=pd.read_csv(feature).set_index('sample_id'); assert frame.index.is_unique
    category=f['category'].numpy().astype(np.int64)
    raw=np.column_stack([frame.loc[ids,FEATURES[:21]].to_numpy(float),category])
    del frame
    targets=f['targets'].numpy().astype(np.float64)
    assert targets.shape==(1468,2) and np.isfinite(targets).all() and (targets>0).all()
    d=feature_frame(raw); original=f['concepts'].numpy().astype(np.float64)
    assert np.array_equal(geom.transform(raw),original)
    imq_design=geom.imq._design(d,False)
    time_design=geom.time._design(d,False)
    details={}; blocks_out=[]; intercepts_out=[]; block_leverages=[]; native_logs=[]; native_deleted_logs=[]

    def solve_family(name,D,Y,L,widths,names,native_B,native_a):
        n,p=D.shape; assert sum(widths)==p
        Y=np.asarray(Y,float).reshape(n,-1)
        native_B=np.asarray(native_B,float).reshape(p,-1);native_a=np.asarray(native_a,float).reshape(-1)
        meanD=D.mean(0); meanY=Y.mean(0);X=D-meanD
        K=X.T@X+L; cf=cho_factor(K,lower=True,check_finite=True)
        B=cho_solve(cf,X.T@(Y-meanY));a=meanY-meanD@B
        fitted=D@B+a;native=D@native_B+native_a
        solve_delta=float(abs(fitted-native).max());assert solve_delta<1e-8,(name,'sourcefull',solve_delta)
        V=cho_solve(cf,X.T);h=1/n+np.einsum('ij,ji->i',X,V)
        den=1-h;assert np.isfinite(V).all() and np.min(den)>1e-8,(name,'leverage',den.min())
        residual=Y-fitted;scale=residual/den[:,None]
        ai=1/n-meanD@V
        deleted_a=a[None,:]-ai[:,None]*scale
        ends=np.cumsum([0]+list(widths));old=[];deleted=[];H=[]
        for lo,hi in zip(ends[:-1],ends[1:]):
            hv=np.einsum('ij,ji->i',D[:,lo:hi],V[lo:hi]);H.append(hv)
            old.append(D[:,lo:hi]@B[lo:hi]);deleted.append(old[-1]-hv[:,None]*scale)
        old=np.stack(old,1);deleted=np.stack(deleted,1);H=np.column_stack(H)
        strict_deleted=deleted.sum(1)+deleted_a
        identity=fitted-h[:,None]*scale
        assert abs(strict_deleted-identity).max()<1e-8
        assert abs(H.sum(1)+ai-h).max()<1e-9
        explicit=[]
        for i in plan['explicit_delete_indices']:
            # Exact n-1 solve of the same frozen design and penalty, free intercept.
            keep=np.arange(n)!=i;Dt=D[keep];Yt=Y[keep]
            mx=Dt.mean(0);my=Yt.mean(0);Xt=Dt-mx
            cfi=cho_factor(Xt.T@Xt+L,lower=True,check_finite=True)
            Bi=cho_solve(cfi,Xt.T@(Yt-my));aa=my-mx@Bi
            check=D[i]@Bi+aa;pp=np.stack([D[i,lo:hi]@Bi[lo:hi] for lo,hi in zip(ends[:-1],ends[1:])])
            err=float(abs(check-strict_deleted[i]).max());be=float(abs(pp-deleted[i]).max())
            ce=float(abs(aa-deleted_a[i]).max())
            assert err<2e-7 and be<2e-6 and ce<2e-6,(name,i,err,be,ce)
            explicit.append(dict(index=i,id_sha256=hashlib.sha256(ids[i].encode()).hexdigest(),prediction_log_max_abs=err,block_max_abs=be,intercept_max_abs=ce,pass_check=True))
        details[name]={'design_columns':p,'target_columns':Y.shape[1],
            'original_prediction_vs_saved_log_max_abs':solve_delta,
            'smoother_effective_df':float(h.sum()),'leverage':summary(h),'one_minus_leverage':summary(den),
            'near_singular_denominators':int((den<1e-4).sum()),'intercept_own_label_sensitivity':summary(ai),
            'blocks':[dict(name=k,width=int(w),signed_own_label_sensitivity=summary(v),concept_shift=[summary(deleted[:,j,t]-old[:,j,t]) for t in range(Y.shape[1])]) for j,(k,w,v) in enumerate(zip(names,widths,H.T))],
            'explicit_n_minus_one_checks':explicit,'native_log_shift':[summary(strict_deleted[:,t]-native[:,t]) for t in range(Y.shape[1])],
            'penalty_convention':'same unscaled sum-square loss penalty; no n/(n-1) or penalty retune',
            'conditional_not_complete_crossfit':True}
        return dict(original=old,deleted=deleted,original_intercept=a,deleted_intercept=deleted_a,
                    h=h,block_h=H,intercept_h=ai,native=native,native_deleted=strict_deleted)

    imq=solve_family('IMQ',imq_design,np.log(targets),geom.imq.alpha*np.eye(imq_design.shape[1]),
        geom.imq_widths,UC+['fuel_rate*all_quality'],geom.imq.model.coef_.T,geom.imq.model.intercept_)
    spl=solve_family('PSpline',time_design,np.log(targets[:,1:2]),geom.time.penalty_,
        geom.time_widths,V16_TIME_COLS+[a+'*'+b for a,b in V16_TIME_PAIRS],geom.time.coef,geom.time.ymean)
    latent_blocks=imq['deleted'][:,:,0]-.35*imq['deleted'][:,:,1]
    deleted=np.column_stack([latent_blocks,spl['deleted'][:,:,0]])
    deleted_intercepts=np.column_stack([imq['deleted_intercept'][:,0]-.35*imq['deleted_intercept'][:,1],spl['deleted_intercept'][:,0]])
    original_intercepts=np.asarray(geom.intercepts,dtype=float)
    strictlog=np.column_stack([deleted[:,:14].sum(1)+deleted_intercepts[:,0],deleted[:,14:].sum(1)+deleted_intercepts[:,1]])
    fixedlog=np.column_stack([deleted[:,:14].sum(1)+original_intercepts[0],deleted[:,14:].sum(1)+original_intercepts[1]])
    def physical(logs):return np.exp(np.column_stack([logs[:,0]+.35*logs[:,1],logs[:,1]]))
    native=geom.native_predict(raw); native_deleted=physical(strictlog); fixed_deleted=physical(fixedlog)
    def metrics(pred):
        e=abs(pred-targets);w=e.sum(0)/targets.sum(0)
        return dict(mae=e.mean(0).tolist(),wmape=w.tolist(),score=float(100*(1-w.mean())),rows=len(targets),meaning='SameFIT training diagnostic only, not heldout/generalization or official')
    inter_shift=deleted_intercepts-original_intercepts
    private=OUT/'private';private.mkdir(exist_ok=True)
    packet=private/'FIT_CONCEPT_INTERVENTION.npz'
    np.savez_compressed(packet,ids=np.asarray(ids),category=category,
       original_concepts=original,deleted_concepts=deleted,
       original_intercepts=original_intercepts,deleted_intercepts=deleted_intercepts,
       native_intercept_log_shift=inter_shift,
       imq_leverage=imq['h'],time_leverage=spl['h'],imq_block_sensitivity=imq['block_h'],time_block_sensitivity=spl['block_h'])
    predfile=private/'NATIVE_FIT_DIAGNOSTIC.npz'
    np.savez_compressed(predfile,ids=np.asarray(ids),native_original=native,native_conditional_deleted=native_deleted,
                        fixed_original_intercepts_deleted_concepts=fixed_deleted)
    result={'status':'CONDITIONAL_FIXED_DESIGN_SELF_INFLUENCE_DIAGNOSTIC_COMPLETE','time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'plan_sha256':sha(OUT/'PLAN.json'),'source_script_sha256':sha(__file__),'scope':'1468FIT only',
      'geometry_files_read':['FIT.pt','geometry.pkl','official train feature-only CSV'],'query_features_packet_read':False,
      'query_outer_test_original689_labels_read':False,'neural_optimization_updates':0,'saved_neural_models_decoded':0,
      'linear_estimator_full_and_explicit_delete_solves_are_diagnostics':True,
      'formulas':{'conditional_delete':'beta_-i=beta-Ainv*z_i*(y_i-yhat_i)/(1-hii)','penalty':'fixed original; intercept unpenalized; scaler/knots/design fixed','block_sensitivity':'h_ib = P_ib * Ainv_design_rhs_ib; includes signed block contribution; intercept sensitivity separately retained','concept_geometry':'14 latent(logIron-.35logTime) block contributions +13 logTime contributions'},
      'families':details,
      'metrics':{'native_original':metrics(native),'native_conditional_deleted':metrics(native_deleted),'fixed_original_intercepts_deleted_concepts':metrics(fixed_deleted)},
      'concept_shift':[dict(index=j,summary=summary(deleted[:,j]-original[:,j])) for j in range(27)],
      'intercept_log_shift':[summary(inter_shift[:,j]) for j in range(2)],
      'private_packet':{'path':str(packet),'sha256':sha(packet),'keys':['ids','category','original_concepts','deleted_concepts','original_intercepts','deleted_intercepts','native_intercept_log_shift','imq_leverage','time_leverage','imq_block_sensitivity','time_block_sensitivity'],'contains_targets':False,'neural_normalization':'retain prior saved statistics unchanged; do not refit to deletedconcepts','intercept_warning':'Default savedNN decode changes27concepts only and preserves its original intercept. This differs from exact native conditionaldelete. Separate nativeinterceptshift must not be silently injected.'},
      'private_native_prediction':{'path':str(predfile),'sha256':sha(predfile),'contains_targets':False},
      'limits':['Conditional delete with fixed supervised feature preprocessing/knots/design, not entire n-1 retrain or crossfit.','FIT direct labels only; no independent generalization proof.','Large native self-influence does not prove learned NN shortcut: need frozen0/500 comparison under identical intervention.','No candidate, deploymentrecipe or gain prediction.'],
      'elapsed_seconds':time.perf_counter()-start,'thread_limit':2}
    dump(OUT/'RESULT.json',result)
    print(json.dumps({'status':result['status'],'metrics':result['metrics'],'df':{k:v['smoother_effective_df'] for k,v in details.items()},'packet':str(packet),'elapsed_seconds':result['elapsed_seconds']},ensure_ascii=False))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        import traceback
        dump(OUT/'FAILED.json',dict(error=repr(exc),traceback=traceback.format_exc(),time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        raise
