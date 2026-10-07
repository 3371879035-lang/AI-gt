"""Small generated graphs only; zero official fits/data/models."""
import os,sys,json,pathlib
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from graph_diffusion import fit,Model,backend


def run():
    np,_,_,_=backend();rng=np.random.default_rng(20261004)
    names=['spout_no']+['generated_'+str(i) for i in range(21)]
    x=rng.normal(size=(40,22));x[:,0]=np.arange(40)%2+1
    y=20+np.sin(x[:,1])*4+rng.normal(size=40);ids=list(range(40))
    q=rng.normal(size=(7,22));q[:,0]=1;qi=list(range(100,107));checks=0
    def check(value):
        nonlocal checks
        if not value:raise AssertionError('Generatedscientific contract')
        checks+=1
    c=fit(fit_x=x,fit_time=y,names=names,fit_ids=ids,arm='onehop_raw_labels')
    t=fit(fit_x=x,fit_time=y,names=names,fit_ids=ids,arm='screened_multihop_labels')
    check(np.array_equal(c.values,y));check(abs(t.values-y).max()>1e-6)
    check(t.certificate['system_relative_residual']<1e-9)
    check(t.certificate['fitted_memory_graph_energy']<t.certificate['raw_memory_graph_energy'])
    check(np.isfinite(t.predict(q,qi)).all())
    check((t.values>0).all() and t.values.min()>=y.min()-1e-9 and t.values.max()<=y.max()+1e-9)
    state=t.state();out=t.predict(q,qi);r=Model.restore(json.loads(json.dumps(state)))
    check(np.array_equal(out,r.predict(q,qi)))
    perm=rng.permutation(40);other=fit(fit_x=x[perm],fit_time=y[perm],names=names,fit_ids=np.asarray(ids)[perm].tolist(),arm='screened_multihop_labels')
    check(np.allclose(out,other.predict(q,qi),rtol=1e-12,atol=1e-12))
    order=rng.permutation(7);check(np.allclose(out[order],t.predict(q[order],np.asarray(qi)[order].tolist()),rtol=0,atol=0))
    const=fit(fit_x=x,fit_time=np.full(40,17.),names=names,fit_ids=ids,arm='screened_multihop_labels')
    check(np.allclose(const.values,17.,rtol=1e-13,atol=1e-13));check(np.allclose(const.predict(q,qi),17.,rtol=1e-13,atol=1e-13))
    altered_y=y.copy();altered_y[0]+=5
    changed=fit(fit_x=x,fit_time=altered_y,names=names,fit_ids=ids,arm='screened_multihop_labels')
    check(np.count_nonzero(abs(changed.values-t.values)>1e-9)>16)
    before=json.dumps(t.state(),sort_keys=True);t.predict(q+2,qi);check(before==json.dumps(t.state(),sort_keys=True))
    try:t.predict(x,ids)
    except ValueError:checks+=1
    else:raise AssertionError('Selfquery passed as honestquery')
    check(np.isfinite(t.predict(x,ids,allow_training_self_eval=True)).all())
    degenerate=np.zeros((40,22));degenerate[:,0]=1
    tied=fit(fit_x=degenerate,fit_time=np.full(40,9.),names=names,fit_ids=ids,arm='screened_multihop_labels')
    check(np.isfinite(tied.predict(q,qi)).all())
    broken=t.state();broken['values']=[0.]*40
    try:Model.restore(broken)
    except ValueError:checks+=1
    else:raise AssertionError('Malformed persistedstate')
    try:fit(fit_x=x,fit_time=y,names=names,fit_ids=ids,arm='screened_multihop_labels',query_labels=y)
    except TypeError:checks+=1
    else:raise AssertionError('Query label API')
    for args in (dict(fit_time=-y),dict(fit_ids=[0]*40),dict(arm='retuned')):
        d=dict(fit_x=x,fit_time=y,names=names,fit_ids=ids,arm='screened_multihop_labels');d.update(args)
        try:fit(**d)
        except ValueError:checks+=1
        else:raise AssertionError('Invalidsourceboundary')
    return dict(status='GENERATED_GRAPH_CONTRACTS_PASS',checks=checks,generated_supervised_solves=5,
                official_fit_calls=0,official_target_decodes=0,model_checkpoint_loads=0,
                serving_state_restorations_generated=1,training_self_eval_honest_LOO=False,
                source_has_no_querylabel_or_parent_fit_api=True)

if __name__=='__main__':
    p=pathlib.Path(__file__).resolve().parent
    (p/'GRAPH_GENERATED_REPORT.json').write_text(json.dumps(run(),indent=2)+'\n',encoding='utf-8')
