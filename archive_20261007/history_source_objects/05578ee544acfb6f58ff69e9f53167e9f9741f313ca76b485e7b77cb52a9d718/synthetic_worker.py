"""Small generated32x22 contract: no official arrays or historical weights opened."""
import copy,pathlib,sys
import anchor_common as c
def run(token):
    d=c.own(c.H/'SYNTHETIC');c.verify_reservation(__file__,d/'START.json',token)
    p=c.primitives();guard=c.guard(p);guard.admission();c.native();c.write(d/'START.json',c.identity(__file__),exclusive=True)
    import numpy as np,torch
    torch.set_num_interop_threads(1);torch.set_num_threads(1)
    limits,native=c.native_check();guard.check()
    from learner import warm_module,FitOnly,state_hash,restore
    m,_=warm_module();recipe=c.read(c.H/'sealed/W07_RECIPE.json')
    sourcepath=pathlib.Path(recipe['jobs']['pool_base_260975']['module'])
    # Architecture source only, copied text path already source-bound by READY.
    sourcefile=pathlib.Path(c.read(c.H.parent/'BUNDLE_INVENTORY.json')['stages']['selection']['mutable13'][0]['source']['path'])
    source=sourcefile.read_text('utf-8-sig');distribution=c.load(sourcefile,'_generated_distribution')
    names=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
    rng=np.random.default_rng(1901);x=rng.normal(size=(32,22));query=rng.normal(size=(9,22));y=np.c_[np.full(32,500.),100+2*x[:,0]]
    checkpoints=[];coeff=[]
    for index in range(13):
        config=copy.deepcopy(recipe['jobs']['pool_base_260975']['recipe']);config['width']=4;config['depth']=1
        config=distribution.validate_recipe(config);cols=[names.index(n) for n in config['input_features']]
        net=distribution._model(len(cols),y,[1],config,700+index)
        checkpoints.append(dict(recipe=config,cols=[1],seed=700+index,state_dict=copy.deepcopy(net.state_dict()),center=x[:,cols].mean(0).tolist(),scale=x[:,cols].std(0).tolist()))
        coeff.append(.05267857142857143 if index==0 else .03125)
    config=dict(coefficients=coeff,freeze_bodies=False,objective='pooled',max_epochs=20,batch_size=128,learning_rate=.0003,weight_decay=0.,sharp_radius=.05)
    results={};initials=[];epoch0=[];orders=[]
    parent=np.c_[np.full(9,500.),100+query[:,0]]
    for arm,shift in (('oof_training_anchor',7.),('fullfit_function_anchor',-7.)):
        model=m.JointExperts(config,names,261002,copy.deepcopy(checkpoints),[source]*13);model.loss_scale=float(y[:,1].mean())
        init=state_hash(model.network);initials.append(init)
        with torch.no_grad():
            inputs=model.network.inputs(query);anchors=model.anchor_network.values(inputs)
            explicit=parent.copy();explicit[:,1]+=model.network.delta(inputs,anchors,model.loss_scale).numpy()
        assert np.array_equal(explicit,parent);epoch0.append(__import__('hashlib').sha256(explicit.tobytes()).hexdigest())
        trainer=FitOnly(model,x,y[:,1],y[:,1]+shift);curves=[]
        for e in range(1,21):curves.append(trainer.epoch(e,guard.check))
        orders.append(trainer.order_sha256);pred=model.predict(query,parent);path=d/(arm+'.joblib');model.save(path)
        fresh=restore(path);assert state_hash(fresh.network)==state_hash(model.network)
        same=fresh.predict(query,parent);assert np.array_equal(same,pred)
        reverse=fresh.predict(query[::-1].copy(),parent[::-1].copy())[::-1]
        batch=np.vstack([fresh.predict(query[i:i+3],parent[i:i+3]) for i in range(0,len(query),3)])
        from metadata_contracts import cold_errors
        precision=cold_errors(True,float(max(abs(reverse[:,0]-same[:,0]).max(),abs(batch[:,0]-same[:,0]).max())),float(max(abs(reverse[:,1]-same[:,1]).max(),abs(batch[:,1]-same[:,1]).max())))
        with (d/(arm+'.npy')).open('xb') as f:np.save(f,same,allow_pickle=False)
        results[arm]=dict(initial_state_sha256=init,terminal_state_sha256=state_hash(model.network),model_sha256=c.sha(path),
            query_sha256=c.sha(d/(arm+'.npy')),epochs=20,optimizer_updates=trainer.updates,training_vjps=trainer.training_vjps,sharpness_vjps=trainer.sharpness_vjps,
            precision_proof=precision,terminal_native_time_range=[float(same[:,1].min()),float(same[:,1].max())],curves=curves)
    assert initials[0]==initials[1] and epoch0[0]==epoch0[1] and orders[0]==orders[1]
    assert results[c.ARMS[0]]['terminal_state_sha256']!=results[c.ARMS[1]]['terminal_state_sha256']
    guard.check();c.write(d/'REPORT.json',dict(status='PASS_GENERATED_PAIR20_SAVE_RESTORE_CONTRACT',generated_shape=[32,22],query_shape=[9,22],
        generated_fit_calls=2,generated_terminal_restores=2,official_arrays_decoded=0,historical_numeric_checkpoints_loaded=0,official_fits=0,
        same_initial_state_and_epoch0=True,same20_orders=True,only_training_base_intervention=True,arms=results,
        resources=guard.report(),native=native,identity=c.identity(__file__)),exclusive=True)
if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='--reservation-token':raise ValueError('Generated-only reserved helper')
    run(sys.argv[2])
