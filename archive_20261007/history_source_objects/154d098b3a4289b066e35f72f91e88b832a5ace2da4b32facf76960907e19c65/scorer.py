"""Independent B scorer after all states persisted/cold; never fits/loads a model."""
import common as c
def score():
    ready,g=c.gate('scorer',verify_inputs=True)
    pair=c.read(c.H/'PAIR_COMPLETE.json')
    if pair['fit_calls']!=4 or pair['sparse_solves']!=2 or pair['fresh_states']!=4 or len(pair['persisted'])!=4 or len(pair['cold'])!=4:raise ValueError('Complete fixed pair required before B truth')
    for key,digest in pair['persisted'].items():
        d=c.H/'PRIVATE'/key;c.persisted(d)
        if c.sha(d/'PERSISTED.json')!=digest:raise ValueError('Pair persisted binding')
    for key,entry in pair['cold'].items():
        r=c.read(entry['receipt'])
        if c.sha(entry['receipt'])!=entry['sha256'] or r['persisted_sha256']!=pair['persisted'][key]:raise ValueError('Pair cold binding')
    p=c.primitives();guard=c.guard(p);guard.admission();c.native()
    c.write(c.H/'SCORER_START.json',c.identity(__file__),exclusive=True)
    import numpy as np
    held,native=c.native_check();guard.check()
    # This import has no numeric work, only the source-bound selective function.
    from packet_prepare import decoder
    record=c.read(c.H/'CAPSULES/selected.json');boundary=record['stage_boundary'];b=boundary['query_ids']
    with np.load(c.H/'CAPSULES/selected.npz',allow_pickle=False) as z:
        parent=z['query_parent'].copy()
    # nrows from X header/array, never full target payload decoding.
    dataset=c.INPUT/'data/dataset.npz'
    with np.load(dataset,allow_pickle=False) as z:nrows=len(z['X'])
    raw=decoder(np)(dataset,nrows,b);truth=raw[b];del raw
    if not np.isfinite(truth).all() or (truth<=0).any():raise ValueError('Positive B truth only')
    metrics={}
    def measure(pred):
        if pred.shape!=truth.shape or not np.isfinite(pred).all() or (pred<=0).any():raise ValueError('Prediction shape/native units')
        return dict(Iron_mae_ton=float(abs(pred[:,0]-truth[:,0]).mean()),Time_mae_min=float(abs(pred[:,1]-truth[:,1]).mean()),
                    Iron_wmape=float(abs(pred[:,0]-truth[:,0]).sum()/abs(truth[:,0]).sum()),
                    Time_wmape=float(abs(pred[:,1]-truth[:,1]).sum()/abs(truth[:,1]).sum()))
    metrics['parent']=measure(parent)
    for arm in c.ARMS:
        pred=np.load(c.H/'PRIVATE'/arm/'selected/EXPECTED.npy',allow_pickle=False)
        if not np.array_equal(pred[:,0],parent[:,0]):raise ValueError('Iron parent exact')
        metrics[arm]=measure(pred)
    matched=dict(data_hash=record['data_hash'],fit_hash=boundary['fit_hash'],query_hash=boundary['query_hash'],fold='dev0',
                 units=boundary['units'],metric='MAE',parent_recipe_hash=record['parent_recipe_hash'],parent_stage_hash=record['parent_stage_hash'])
    proof={}
    for arm in c.ARMS:
        settings=c.read(c.H/'PRIVATE'/arm/'selected/SETTINGS.json');actual=settings['stage_boundary']
        if settings['capsule_record_sha256']!=c.sha(c.H/'CAPSULES/selected.json'):raise ValueError('Exact selected capsule provenance')
        arm_matched=dict(data_hash=settings['data_hash'],fit_hash=actual['fit_hash'],query_hash=actual['query_hash'],fold=actual['fold'],
                         units=actual['units'],metric='MAE',parent_recipe_hash=settings['parent_recipe_hash'],parent_stage_hash=settings['parent_stage_hash'])
        proof[arm]=c.kernel().matched_comparison(matched,arm_matched)
    t=metrics[c.ARMS[1]]['Time_mae_min'];one=metrics[c.ARMS[0]]['Time_mae_min'];par=metrics['parent']['Time_mae_min']
    guard.check()
    report=dict(status='COMPLETE_LOCAL_FIXED_DEV0_GRAPH_PAIR',scope='LOCAL_ONLY_ALL_DEV_PREVIOUSLY_USED',fold='dev0',
            matched=matched,fit_query_contract=boundary,boundary_pass=True,matched_comparison_pass=True,
            comparison_proof=proof,target='Time',trained_targets=['Time'],complete=True,actual_fit_calls=4,sparse_solves=2,
            fresh_states=4,epochs=0,optimizer_updates=0,vjp_calls=0,metrics=metrics,
            delta_vs_parent=t-par,treatment_minus_control_min=t-one,proposed_dev1_eligible=t<min(par,one),
            requires_root_result_review_before_dev1=True,automatic_dev1_or_fullfit=False,
            scored_target_ids=b,va_truth_decoded=0,official_gain=False,release_pipeline_action='PENDING_ROOT_REVIEW',
            pair_complete_sha256=c.sha(c.H/'PAIR_COMPLETE.json'),science_sha256=c.SCI_HASH,resources=guard.report(),native=native)
    report['result_class']=c.kernel().classify_result(report)
    c.write(c.H/'REPORT.json',report,exclusive=True)
    c.write(c.H/'RESULT_SIGNAL.json',dict(status='NEW_COMPLETE_LOCAL_RESULT_REQUIRES_ROOT_REFLECTION',report_sha256=c.sha(c.H/'REPORT.json'),
           ready_sha256=c.sha(c.H/'READY.json'),science_sha256=c.SCI_HASH,actual_fit_calls=4,fold='dev0',official_gain=False),exclusive=True)
if __name__=='__main__':score()
