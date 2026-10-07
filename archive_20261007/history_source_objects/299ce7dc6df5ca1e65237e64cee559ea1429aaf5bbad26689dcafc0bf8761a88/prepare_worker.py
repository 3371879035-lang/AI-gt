"""One reserved stage: exact19 target-free replay and FIT-only packet, no fitting."""
import pathlib,sys
import anchor_common as c
def rows_ref(d,name,ids):
    path=d/'ROWS'/(name+'.json');c.write(path,[str(i) for i in ids],exclusive=True)
    return dict(path=path.relative_to(c.R).as_posix(),sha256=c.sha(path))
def teacher_audits(stage,d):
    parent=c.read(c.GRAPH/'CAPSULES'/(stage+'.json'));fit=parent['stage_boundary']['fit_ids'];query=parent['stage_boundary']['query_ids']
    frozenpath=c.R/'assets/frozen_inputs/data/parents_w07/dev0/metadata.json';frozen=c.read(frozenpath)
    trace_ref=dict(path=frozenpath.relative_to(c.R).as_posix(),sha256=c.sha(frozenpath))
    prefix='selection_train_oof/' if stage=='selected' else 'outer_train_oof/'
    audits=[]
    def ancestors(value,allowed,excluded):
        if isinstance(value,dict):
            for k,v in value.items():
                if k in ('fit_idx','calibration_fit_idx','inner_train_global_idx','inner_stop_global_idx'):
                    if not set(v)<=allowed or set(v)&excluded:raise ValueError('Teacher ancestor escaped parent FIT/query exclusion')
                ancestors(v,allowed,excluded)
        elif isinstance(value,list):
            for v in value:ancestors(v,allowed,excluded)
    for number,t in enumerate(t for t in frozen['fit_trace'] if t['stage'].startswith(prefix)):
        blockfit=t['fit_idx'];blockquery=t['eval_idx']
        if set(blockfit)&set(blockquery) or not set(blockfit+blockquery)<=set(fit):raise ValueError('Stage OOF block')
        ancestors(t['detail'],set(blockfit),set(blockquery+query))
        audits.append(dict(use_kind='row_excluded_oof',fit_rows=rows_ref(d,'oof'+str(number)+'_fit',blockfit),
            prediction_rows=rows_ref(d,'oof'+str(number)+'_query',blockquery),self_label_paths_declared=False,
            fit_scope='current_nested_fold',global_oof_resplit=False,ancestor_label_rows_within_fit=True,
            data_sha256=parent['data_hash'],units=parent['stage_boundary']['units'],
            ancestor_trace_ref=trace_ref,ancestor_trace_pointer=['fit_trace',frozen['fit_trace'].index(t)]))
    full=next(t for t in frozen['fit_trace'] if t['stage']==('selection_valid' if stage=='selected' else 'outer_valid'))
    ancestors(full['detail'],set(fit),set(query))
    audits.append(dict(use_kind='supervised_self_fit_anchor',usage_domain='supervised_fit_loss_anchor',fit_rows=rows_ref(d,'fullfit_teacher_fit',fit),
        prediction_rows=rows_ref(d,'self_anchor_prediction',fit),self_label_paths_declared=True,
        fit_scope='current_nested_fold',global_oof_resplit=False,ancestor_label_rows_within_fit=True,
        honest_oof_risk=False,query_label_ancestors_excluded=True,data_sha256=parent['data_hash'],units=parent['stage_boundary']['units'],
        ancestor_trace_ref=trace_ref,ancestor_trace_pointer=['fit_trace',frozen['fit_trace'].index(full)]))
    return audits
def prepare(stage,token):
    if stage not in c.STAGES:raise ValueError('Fixed stage')
    ready,g=c.gate('replay',inputs=True);d=c.own(c.H/'REPLAY'/stage)
    c.verify_reservation(__file__,d/'START.json',token);p=c.primitives();guard=c.guard(p);guard.admission();c.native()
    c.write(d/'START.json',c.identity(__file__),exclusive=True)
    import numpy as np,torch
    torch.set_num_interop_threads(1)
    limits,native=c.native_check();guard.check();meta,proof=c.stage_boundary(stage)
    with np.load(c.GRAPH/'CAPSULES'/(stage+'.npz'),allow_pickle=False) as z:
        if set(z.files)!=c.base.CAPSULE_KEYS:raise ValueError('Only physically FIT-labelled original capsule')
        arrays={k:z[k].copy() for k in z.files}
    if arrays['fit_ids'].tolist()!=meta['stage_boundary']['fit_ids'] or arrays['query_ids'].tolist()!=meta['stage_boundary']['query_ids']:raise ValueError('Ordered capsule IDs')
    frozenparent=c.R/'assets/frozen_inputs/data/parents_w07/dev0'
    with np.load(frozenparent/'predictions.npz',allow_pickle=False) as z:
        field='selection_train_oof' if stage=='selected' else 'train_oof';index='selection_train_idx' if stage=='selected' else 'train_idx'
        if not np.array_equal(z[index],arrays['fit_ids']):raise ValueError('Stage OOF exact FIT ordering')
        arrays['fit_oof_time']=z[field][:,1].copy()
    from full_replayer import FullFunction
    function=FullFunction(stage)
    query=function.predict(arrays['query_x'],arrays['names'].tolist(),arrays['query_ids'].tolist(),'excluded_query')
    if not np.array_equal(query,arrays['query_parent']):raise ValueError('Full19 target-free cached parent exact replay; zero fallback')
    fit=function.predict(arrays['fit_x'],arrays['names'].tolist(),arrays['fit_ids'].tolist(),'supervised_self_fit_anchor')
    arrays['fit_fullfit_time']=fit[:,1].copy();guard.check()
    from learner import construct,state_hash
    initial=construct(stage,arrays['names'].tolist());initial.loss_scale=float(arrays['fit_time'].mean())
    initial.network.eval()
    with torch.no_grad():
        inputs=initial.network.inputs(arrays['query_x']);anchor=initial.anchor_network.values(inputs)
        actual=query.copy();actual[:,1]+=initial.network.delta(inputs,anchor,initial.loss_scale).numpy()
    if not np.array_equal(actual,query):raise ValueError('Actual network epoch0 strong query function exact; zero fallback')
    with (d/'CAPSULE.npz').open('xb') as f:np.savez(f,**arrays)
    with (d/'EPOCH0_QUERY.npy').open('xb') as f:np.save(f,actual,allow_pickle=False)
    with (d/'FIT_FULL_FUNCTION.npy').open('xb') as f:np.save(f,fit,allow_pickle=False)
    torch.save(dict(network=initial.network.state_dict(),state_sha256=state_hash(initial.network),seed=c.SEED),d/'INITIAL.pt')
    inventory=c.read(c.H.parent/'BUNDLE_INVENTORY.json')['stages']['selection' if stage=='selected' else 'refit']
    audits=teacher_audits(stage,d);guard.check()
    record=dict(status='ACTUAL_FULL19_TARGETFREE_REPLAY_AND_EPOCH0_EXACT',stage=stage,stage_boundary=meta['stage_boundary'],
        original_capsule_record_sha256=c.sha(c.GRAPH/'CAPSULES'/(stage+'.json')),original_capsule_sha256=meta['capsule_sha256'],
        parent_recipe_hash=meta['parent_recipe_hash'],parent_stage_hash=meta['parent_stage_hash'],data_hash=meta['data_hash'],
        source_sha256=c.source_hash(),full19_query_replay_exact=True,actual_epoch0_exact=True,
        original_round10_preserved=True,initial_network_eval=True,initial_anchor_eval=True,query_truth_decoded=0,teacher_fit_audits=audits,
        component_bindings=inventory,initial_state_sha256=state_hash(initial.network),
        initial_anchor_state_sha256=state_hash(initial.anchor_network),epoch0_query_sha256=c.sha(d/'EPOCH0_QUERY.npy'),
        canonical_forward_calls=function.canonical_forward_calls,pool_checkpoint_deserializations=function.pool_checkpoint_deserializations,
        new_fit_calls=0,files={n:c.sha(d/n) for n in ('CAPSULE.npz','EPOCH0_QUERY.npy','FIT_FULL_FUNCTION.npy','INITIAL.pt')},
        resources=guard.report(),native=native,identity=c.identity(__file__))
    c.write(d/'REPLAY.json',record,exclusive=True)
if __name__=='__main__':
    if len(sys.argv)!=4 or sys.argv[2]!='--reservation-token':raise ValueError('Reserved stage controller only')
    prepare(sys.argv[1],sys.argv[3])
