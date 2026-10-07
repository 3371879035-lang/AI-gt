"""Only FIT-labelled packet IO. Learner receives no query X/y/parent or epoch selector."""
import shutil,sys
import anchor_common as c
def fit(arm,stage,token):
    if arm not in c.ARMS or stage not in c.STAGES:raise ValueError('Frozen arm/stage')
    c.gate('fit');d=c.own(c.H/'PRIVATE'/arm/stage);c.verify_reservation(__file__,d/'START.json',token)
    p=c.primitives();guard=c.guard(p);guard.admission();c.native();c.write(d/'START.json',c.identity(__file__),exclusive=True)
    import numpy as np,torch
    torch.set_num_interop_threads(1)
    limits,native=c.native_check();guard.check();replay=c.packet(stage)
    with np.load(c.H/'REPLAY'/stage/'CAPSULE.npz',allow_pickle=False) as z:
        if set(z.files)!=c.KEYS:raise ValueError('Physical FIT-only targets and no query truth')
        a={k:z[k].copy() for k in z.files}
    if a['fit_ids'].tolist()!=replay['stage_boundary']['fit_ids'] or a['query_ids'].tolist()!=replay['stage_boundary']['query_ids']:raise ValueError('Exact ordered FIT/query capsule IDs')
    from learner import construct,FitOnly,state_hash
    model=construct(stage,a['names'].tolist());initial=torch.load(c.H/'REPLAY'/stage/'INITIAL.pt',map_location='cpu',weights_only=True)
    model.network.load_state_dict(initial['network']);model.anchor_network.load_state_dict(initial['network'])
    model.loss_scale=float(a['fit_time'].mean())
    if state_hash(model.network)!=replay['initial_state_sha256'] or state_hash(model.anchor_network)!=replay['initial_anchor_state_sha256']:raise ValueError('Actual same source/name/dtype/shape/parameter bytes, not seed-only')
    shutil.copyfile(c.H/'REPLAY'/stage/'INITIAL.pt',d/'INITIAL.pt')
    baseline=a['fit_oof_time'] if arm==c.ARMS[0] else a['fit_fullfit_time']
    trainer=FitOnly(model,a['fit_x'],a['fit_time'],baseline)
    with (d/'INPUT.npz').open('xb') as f:np.savez(f,X=a['query_x'],query_ids=a['query_ids'],names=a['names'])
    trajectory=[];curves=[]
    def save(epoch):
        guard.check();model.network.eval();pred=model.predict(a['query_x'],a['query_parent'])
        if not np.isfinite(pred).all() or (pred<=0).any() or not np.array_equal(pred[:,0],a['query_parent'][:,0]):raise ValueError('Finite unchanged Iron; no prediction clipping/fallback')
        if epoch==0:
            with torch.no_grad():
                ins=model.network.inputs(a['query_x']);anchor=model.anchor_network.values(ins)
                explicit=a['query_parent'].copy();explicit[:,1]+=model.network.delta(ins,anchor,model.loss_scale).numpy()
            expected=np.load(c.H/'REPLAY'/stage/'EPOCH0_QUERY.npy',allow_pickle=False)
            if not np.array_equal(explicit,expected) or not np.array_equal(pred,expected):raise ValueError('Both actual epoch0 query functions exact')
        target=d/'TRAJECTORY'/('epoch%02d'%epoch);target.mkdir(parents=True,exist_ok=False)
        model.save(target/'MODEL.joblib')
        with (target/'QUERY.npy').open('xb') as f:np.save(f,pred,allow_pickle=False)
        trajectory.append(dict(epoch=epoch,state_sha256=state_hash(model.network),
            model=dict(path=(target/'MODEL.joblib').relative_to(d).as_posix(),sha256=c.sha(target/'MODEL.joblib')),
            prediction=dict(path=(target/'QUERY.npy').relative_to(d).as_posix(),sha256=c.sha(target/'QUERY.npy'))))
        return pred
    save(0);curves.append(dict(epoch=0,train_time_mae=float(abs(baseline-a['fit_time']).mean()),query_metrics_absent=True))
    for epoch in range(1,c.EPOCHS+1):curves.append(trainer.epoch(epoch,guard.check));terminal=save(epoch)
    shutil.copyfile(d/trajectory[-1]['model']['path'],d/'MODEL.joblib')
    with (d/'EXPECTED.npy').open('xb') as f:np.save(f,terminal,allow_pickle=False)
    c.write(d/'TRAJECTORY_MANIFEST.json',dict(states=trajectory,terminal_epoch=20,selection_by_query_truth=False),exclusive=True)
    c.write(d/'CURVES.json',dict(curves=curves,terminal_epoch=20,query_metrics_absent=True),exclusive=True)
    settings=dict(arm=arm,stage=stage,epochs=20,seed=c.SEED,optimizer='sam',sharp_radius=.05,learning_rate=.0003,weight_decay=0.,batch_size=128,gradient_clip=5.,freeze_bodies=False,
        initial_state_sha256=replay['initial_state_sha256'],initial_anchor_state_sha256=replay['initial_anchor_state_sha256'],epoch0_query_sha256=trajectory[0]['prediction']['sha256'],
        order_sha256=trainer.order_sha256,parent_recipe_hash=replay['parent_recipe_hash'],parent_stage_hash=replay['parent_stage_hash'],data_hash=replay['data_hash'],
        stage_boundary=replay['stage_boundary'],training_anchor_use_kind='row_excluded_oof' if arm==c.ARMS[0] else 'supervised_self_fit_anchor',
        serving_reads_training_anchor=False,replay_receipt_sha256=c.sha(c.H/'REPLAY'/stage/'REPLAY.json'),source_sha256=c.source_hash())
    if settings['epoch0_query_sha256']!=replay['epoch0_query_sha256']:raise ValueError('Same actual epoch0 bytes')
    c.write(d/'SETTINGS.json',settings,exclusive=True);guard.check();c.gate('fit')
    names=('MODEL.joblib','INITIAL.pt','INPUT.npz','EXPECTED.npy','CURVES.json','SETTINGS.json','TRAJECTORY_MANIFEST.json')
    c.write(d/'PERSISTED.json',dict(status='ALL21_STATES_AND_QUERY_PREDICTIONS_SAVED_BEFORE_COLD',arm=arm,stage=stage,
        files={n:c.sha(d/n) for n in names},actual_fit_calls=1,epochs=20,selected_epoch=20,
        optimizer_updates=trainer.updates,training_vjps=trainer.training_vjps,sharpness_vjps=trainer.sharpness_vjps,
        source_sha256=c.source_hash(),stage_boundary=replay['stage_boundary'],query_truth_decoded=0,
        resources=guard.report(),native=native,identity=c.identity(__file__)),exclusive=True)
if __name__=='__main__':
    if len(sys.argv)!=5 or sys.argv[3]!='--reservation-token':raise ValueError('Owned reserved controller only')
    fit(*sys.argv[1:3],sys.argv[4])
