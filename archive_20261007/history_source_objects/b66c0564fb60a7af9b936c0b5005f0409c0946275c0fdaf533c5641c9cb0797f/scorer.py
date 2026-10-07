"""Separate reserved B-only scorer. No model imports/loads, fit, or outer truth."""
import ast,pathlib,sys,zipfile
import anchor_common as c
def selective(np):
    path=pathlib.Path(r'D:\AI+钢铁2\research\20261003_causal_reset\service_objective\teacher_adapter.py')
    tree=ast.parse(path.read_text('utf-8-sig'));body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='selective_targets']
    if len(body)!=1:raise ValueError('Unique inherited selective B decoder')
    scope={'np':np,'zipfile':zipfile};exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),scope)
    return scope['selective_targets']
def score(token):
    c.gate('scorer',inputs=True);c.verify_reservation(__file__,c.H/'SCORER_START.json',token)
    pair=c.read(c.H/'PAIR_COMPLETE.json')
    if pair['actual_fit_calls']!=4 or pair['fresh_states']!=4 or len(pair['persisted'])!=4 or len(pair['cold'])!=4 or pair['epochs_per_state']!=20:raise ValueError('Complete fixed20 pair before B truth')
    for key,digest in pair['persisted'].items():
        c.persisted(c.H/'PRIVATE'/key)
        if c.sha(c.H/'PRIVATE'/key/'PERSISTED.json')!=digest:raise ValueError('Exact completed persistence')
    for key,entry in pair['cold'].items():
        r=c.read(entry['receipt'])
        if c.sha(entry['receipt'])!=entry['sha256'] or r['persisted_sha256']!=pair['persisted'][key] or c.sha(entry['fresh_path'])!=r['fresh_sha256']:raise ValueError('Real complete cold binding')
    p=c.primitives();guard=c.guard(p);guard.admission();c.native();c.write(c.H/'SCORER_START.json',c.identity(__file__),exclusive=True)
    import numpy as np
    limits,native=c.native_check();guard.check();replay=c.packet('selected');boundary=replay['stage_boundary'];b=boundary['query_ids']
    parent=np.load(c.H/'REPLAY/selected/EPOCH0_QUERY.npy',allow_pickle=False)
    dataset=c.R/'assets/frozen_inputs/data/dataset.npz';protocol=c.read(c.R/'assets/frozen_inputs/data/protocol.json')
    raw=selective(np)(dataset,protocol['rows'],b);truth=raw[b].copy();del raw
    def measure(pred):
        if pred.shape!=truth.shape or not np.isfinite(pred).all() or (pred<=0).any():raise ValueError('Native finite positive prediction')
        if not np.array_equal(pred[:,0],parent[:,0]):raise ValueError('Frozen Iron exact parent')
        return dict(Iron_mae_ton=float(abs(pred[:,0]-truth[:,0]).mean()),Time_mae_min=float(abs(pred[:,1]-truth[:,1]).mean()),
            Iron_wmape=float(abs(pred[:,0]-truth[:,0]).sum()/abs(truth[:,0]).sum()),Time_wmape=float(abs(pred[:,1]-truth[:,1]).sum()/abs(truth[:,1]).sum()))
    metrics={'parent':measure(parent)};trajectories={};proof={}
    matched=dict(data_hash=replay['data_hash'],fit_hash=boundary['fit_hash'],query_hash=boundary['query_hash'],fold='dev0',
        units=boundary['units'],metric='MAE',parent_recipe_hash=replay['parent_recipe_hash'],parent_stage_hash=replay['parent_stage_hash'])
    settings=[]
    for arm in c.ARMS:
        d=c.H/'PRIVATE'/arm/'selected';s=c.read(d/'SETTINGS.json');settings.append(s)
        a=s['stage_boundary'];actual=dict(data_hash=s['data_hash'],fit_hash=a['fit_hash'],query_hash=a['query_hash'],fold=a['fold'],units=a['units'],metric='MAE',
            parent_recipe_hash=s['parent_recipe_hash'],parent_stage_hash=s['parent_stage_hash'])
        proof[arm]=c.kernel().matched_comparison(matched,actual);metrics[arm]=measure(np.load(d/'EXPECTED.npy',allow_pickle=False))
        trajectories[arm]=[dict(epoch=row['epoch'],metrics=measure(np.load(d/row['prediction']['path'],allow_pickle=False)),prediction_sha256=row['prediction']['sha256'])
            for row in c.read(d/'TRAJECTORY_MANIFEST.json')['states']]
    from metadata_contracts import pair_initial
    initialproof=pair_initial(settings);t=metrics[c.ARMS[1]]['Time_mae_min'];control=metrics[c.ARMS[0]]['Time_mae_min'];par=metrics['parent']['Time_mae_min']
    guard.check()
    report=dict(status='COMPLETE_LOCAL_FIXED20_ANCHOR_DEV0_PAIR',scope='LOCAL_ONLY_ALL_DEV_PREVIOUSLY_USED',fold='dev0',complete=True,
        matched=matched,fit_query_contract=boundary,boundary_pass=True,matched_comparison_pass=True,comparison_proof=proof,initial_proof=initialproof,
        source_sha256=c.source_hash(),target='Time',trained_targets=['Time'],actual_fit_calls=4,fresh_states=4,terminal_epoch=20,
        optimizer_updates=pair['optimizer_updates'],training_vjps=pair['training_vjps'],sharpness_vjps=pair['sharpness_vjps'],
        metrics=metrics,trajectories=trajectories,trajectory_use='Retrospective mechanism evidence; terminal20 fixed before B decoding, no epoch selection',
        delta_vs_parent=t-par,treatment_minus_control_min=t-control,proposed_dev1_eligible=t<min(par,control),
        requires_root_result_review_before_dev1=True,automatic_dev1_or_fullfit=False,scored_target_ids=b,va_truth_decoded=0,official_gain=False,
        pair_complete_sha256=c.sha(c.H/'PAIR_COMPLETE.json'),release_pipeline_action='NATIVE_ARTIFACTS_PENDING_ROOT_CONFIGURATION_AND_DECISION',resources=guard.report(),native=native)
    report['result_class']=c.kernel().classify_result(report);c.write(c.H/'REPORT.json',report,exclusive=True)
    c.write(c.H/'RESULT_SIGNAL.json',dict(status='NEW_COMPLETE_LOCAL_RESULT_REQUIRES_ROOT_REFLECTION',report_sha256=c.sha(c.H/'REPORT.json'),
        ready_sha256=c.sha(c.H/'READY.json'),source_sha256=c.source_hash(),actual_fit_calls=4,fold='dev0',official_gain=False),exclusive=True)
if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='--reservation-token':raise ValueError('Reserved independent scorer only')
    score(sys.argv[2])
