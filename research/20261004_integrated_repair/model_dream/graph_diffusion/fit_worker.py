"""No dataset, target decoder or scorer import. FIT capsule is the sole label IO."""
import sys
import common as c
def fit_worker(arm,stage,token):
    if arm not in c.ARMS or stage not in c.STAGES:raise ValueError('Fixed arm/stage')
    c.gate('fit');p=c.primitives();d=c.own(c.H/'PRIVATE'/arm/stage)
    c.verify_reservation(__file__,d/'START.json',token);guard=c.guard(p);guard.admission();c.native()
    c.write(d/'START.json',c.identity(__file__),exclusive=True)
    record=c.read(c.H/'CAPSULES'/(stage+'.json'));prep=c.read(c.H/'PREPARED.json')
    if prep['capsules'][stage]!=c.sha(c.H/'CAPSULES'/(stage+'.json')):raise ValueError('Preparation binding')
    boundary=record['stage_boundary'];c.stage_contract(boundary)
    path=c.H/'CAPSULES'/(stage+'.npz')
    if c.sha(path)!=record['capsule_sha256']:raise ValueError('Capsule drift')
    science=c.load(c.H/'science.py','_graph_fit_science');np=science.backend()[0];limits,native=c.native_check();guard.check()
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=c.CAPSULE_KEYS:raise ValueError('Forbidden query target field')
        arrays={name:z[name].copy() for name in z.files}
    if arrays['fit_ids'].tolist()!=boundary['fit_ids'] or arrays['query_ids'].tolist()!=boundary['query_ids']:raise ValueError('Exact ordered capsule IDs')
    model=science.fit(fit_x=arrays['fit_x'],fit_time=arrays['fit_time'],fit_ids=boundary['fit_ids'],names=arrays['names'].tolist(),arm=arm)
    guard.check();c.write(d/'MODEL.json',model.state(),exclusive=True)
    with (d/'INPUT.npz').open('xb') as f:np.savez(f,X=arrays['query_x'],parent=arrays['query_parent'],query_ids=arrays['query_ids'])
    predicted=arrays['query_parent'].copy()
    predicted[:,1]=model.predict(arrays['query_x'],boundary['query_ids'])
    if not np.isfinite(predicted).all() or (predicted<=0).any():raise ValueError('Positive finite native predictions')
    if not np.array_equal(predicted[:,0],arrays['query_parent'][:,0]):raise ValueError('Iron exactly matched parent')
    with (d/'EXPECTED.npy').open('xb') as f:np.save(f,predicted,allow_pickle=False)
    c.write(d/'CURVES.json',dict(kind='ONE_TERMINAL_FIT_NO_EPOCH_SELECTION',certificate=model.certificate,query_metrics_absent=True),exclusive=True)
    c.write(d/'SETTINGS.json',dict(arm=arm,stage=stage,science_sha256=c.SCI_HASH,stage_boundary=boundary,
                     capsule_record_sha256=c.sha(c.H/'CAPSULES'/(stage+'.json')),parent_recipe_hash=record['parent_recipe_hash'],
                     parent_stage_hash=record['parent_stage_hash'],data_hash=record['data_hash']),exclusive=True)
    guard.check();c.gate('fit')
    names=('MODEL.json','INPUT.npz','EXPECTED.npy','CURVES.json','SETTINGS.json')
    c.write(d/'PERSISTED.json',dict(status='MODEL_INPUT_EXPECTED_CURVES_SAVED_BEFORE_COLD',files={n:c.sha(d/n) for n in names},
            actual_fit_calls=1,sparse_solves=model.certificate['solve_calls'],epochs=0,optimizer_updates=0,vjp_calls=0,
            science_sha256=c.SCI_HASH,stage_boundary=boundary,resources=guard.report(),native=native,
            query_truth_decoded=0,identity=c.identity(__file__)),exclusive=True)
if __name__=='__main__':
    if len(sys.argv)!=5 or sys.argv[3]!='--reservation-token':raise ValueError('Controller reservation required')
    fit_worker(sys.argv[1],sys.argv[2],sys.argv[4])
