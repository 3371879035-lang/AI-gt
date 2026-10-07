"""Small adapter-only generated contracts; no gate, official arrays or processes."""
import os,sys,pathlib,json,uuid,io,zipfile
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import run

def actual_contracts():
    module=run.load(run.SCI,'_generated_adapter_science');np=module.backend()[0]
    worker=run.load(run.R/'worker_template.py','_generated_originallearning')
    fixture=run.H/'GENERATED_FIXTURES'/uuid.uuid4().hex;fixture.mkdir(parents=True)
    rng=np.random.default_rng(20261004);x=rng.normal(size=(42,22));x[:,0]=np.arange(42)%2+1
    names=['spout_no']+['generated_'+str(i) for i in range(21)]
    y=np.c_[np.full(42,100.),20+np.cos(x[:,2])*3];y[37:]=np.nan
    indices=dict(selection_train_idx=np.arange(30),selection_valid_idx=np.arange(30,37),train_idx=np.arange(37),valid_idx=np.arange(37,42))
    parents={k:np.c_[np.full(n,101.),np.full(n,21.)] for k,n in (('selection_train_oof',30),('selection_valid_pred',7),('train_oof',37),('valid_pred',5))}
    checked=run.checked_partitions(np,indices,42,canonical=False);checks=0;calls=[];original=module.fit
    def check(v):
        nonlocal checks
        if not v:raise AssertionError('Adaptergenerated contract')
        checks+=1
    def captured(**kw):
        if set(kw)!={'fit_x','fit_time','names','fit_ids','arm'}:raise AssertionError('Extra scientificfitargument')
        calls.append(dict(arm=kw['arm'],fitids=list(kw['fit_ids']),time=kw['fit_time'].copy()))
        return original(**kw)
    module.fit=captured;solves=0;selections={}
    for arm in run.ARMS:
        d=fixture/arm;d.mkdir();state={'phase':'generated','persisted':[]}
        selected,final=worker.learning_calls(run.StageProxy(module,d,indices,arm,lambda:None,state),{'arm':arm},x,y,parents,names,indices,123)
        run.verify_persisted(d);check(state['persisted']==['selection','refit'])
        check(np.array_equal(selected['prediction'][:,0],parents['selection_valid_pred'][:,0]))
        check(np.array_equal(final['prediction'][:,0],parents['valid_pred'][:,0]))
        check(final['curves'][0].get('selection_time_mae_min') is None and np.isnan(y[indices['valid_idx']]).all())
        check(selected['selected_settings']==final['selected_settings'] and selected['selected_settings']['checkpoint_search'] is False)
        check(not selected['curves'][0]['fit_self_eval_honest_LOO'])
        for label in run.STATES:
            with np.load(d/(label+'_INPUT.npz'),allow_pickle=False) as z:
                check(set(z.files)=={'X','parent','query_ids'})
                raw=module.Model.restore(run.read(d/(label+'_MODEL.json')))
                m=run.GraphWrapper(module,raw);out=m.predict(z['X'],z['parent'],z['query_ids'].tolist())
                check(np.array_equal(out,np.load(d/(label+'_EXPECTED.npy'),allow_pickle=False)))
        solves+=selected['diagnostics']['solve_calls']+final['diagnostics']['solve_calls'];selections[arm]=selected['model'].model.state()
    check(len(calls)==4 and solves==2)
    check(all(c['fitids'] in (list(range(30)),list(range(37))) for c in calls))
    # Exposedinner labels can change metric only, never selected model/settings.
    for arm in run.ARMS:
        d=fixture/('changedB_'+arm);d.mkdir();proxy=run.StageProxy(module,d,indices,arm,lambda:None,{'persisted':[]})
        selected=proxy.fit_predict({'arm':arm},x[:30],y[:30],parents['selection_train_oof'],x[30:37],parents['selection_valid_pred'],names,999,selection_y=y[30:37]+15)
        check(selections[arm]==selected['model'].model.state())
    bad={k:v.copy() for k,v in indices.items()};bad['valid_idx']=np.array([0,38,39,40,41])
    try:run.checked_partitions(np,bad,42,canonical=False)
    except ValueError:checks+=1
    else:raise AssertionError('Partitionfallback accepted')
    # InheritedAST decoder tested C/F numeric payloads using generatedZIP only.
    decoder=run.selective_decoder(np);truth=np.c_[np.arange(42)+10,np.arange(42)+20].astype(float)
    for order in ('C','F'):
        path=fixture/('generated_'+order+'.npz');np.savez(path,y=np.array(truth,order=order))
        decoded=decoder(path,42,list(range(37)))
        check(np.array_equal(decoded[:37],truth[:37]) and np.isnan(decoded[37:]).all())
    check('torch' not in sys.modules)
    return dict(status='ADAPTER_GENERATED_ONLY_PASS',checks=checks,generated_graph_fitcalls=6,generated_graph_sparse_solves=3,
                official_fitcalls=0,official_target_rows_decoded=0,actual_checkpoint_loads=0,
                numerical_imports='GeneratedNumPy/SciPy only',child_processes_launched=0,
                inherited_learning_calls_sha256=run.sha(run.R/'worker_template.py'),
                inherited_selective_decoder_sha256=run.sha(run.R/'service_objective/teacher_adapter.py'),
                fixture_relative_path=str(fixture.relative_to(run.H)),generated_receipts_not_actual=True)

if __name__=='__main__':run.write(run.H/'CONTRACT_REPORT.json',actual_contracts())
