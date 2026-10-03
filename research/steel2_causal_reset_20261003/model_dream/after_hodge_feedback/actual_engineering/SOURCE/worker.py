from common import *
import argparse,copy,numbers,subprocess,traceback,types

def main(arm,cold=False):
    if arm not in ('uniform','competition'):raise ValueError('Unknown arm')
    gate,preimport=bind_before_import()
    import numpy as np,torch,psutil
    torch.set_num_threads(1)
    mod=load(MODEL_SOURCE/'leaf_competition.py','_leaf_competition_actual')
    folder=REPORTS/arm;folder.mkdir(parents=True,exist_ok=True);minimum=preimport;rssmax=0.;tick=time.monotonic();last=tick
    def reserve():
        nonlocal minimum,rssmax,last
        if (ROOT/'STOP').exists() or (HERE/'STOP').exists():raise RuntimeError('Explicit stop for owned task')
        minimum=min(minimum,available_gib());rssmax=max(rssmax,psutil.Process().memory_info().rss/2**30)
        if minimum<5:raise MemoryError('Runtime5GiB reserve crossed')
        if time.monotonic()-last>=45:last=time.monotonic();print(json.dumps(dict(arm=arm,alive_seconds=last-tick,min_available_gib=minimum)),flush=True)
    if cold:
        model=mod.Model.load(folder/'refit_model.pt');pred=model.predict(np.load(folder/'outer_X.npy'),np.load(folder/'outer_parent.npy'));reserve();np.save(folder/'fresh.npy',pred);write(folder/'FRESH_RESOURCE.json',dict(preimport_available_gib=preimport,min_available_gib=minimum,max_rss_gib=rssmax,seconds=time.monotonic()-tick));return
    with (folder/'RUN_STARTED.json').open('x',encoding='utf-8') as marker:json.dump(dict(seed=2026100301,source_sha256=SOURCE_HASH),marker)
    write(folder/'ROOT_GATE_SNAPSHOT.json',gate)
    meta=json.loads((ROOT/'data/parents_w07/dev0/metadata.json').read_text('utf-8'))
    if meta['parent_recipe_hash']!='345de1c6df289a45cb5db7737a37c28a8c114b97ffa41a7534e4db3f074872e2' or meta.get('full_training_weights_used') is not False:raise ValueError('Parent legality')
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
    protocol=json.loads((ROOT/'data/protocol.json').read_text('utf-8'))
    if names!=protocol['feature_names'] or len(x)!=protocol['rows']:raise ValueError('Schema')
    with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
        indices={k:z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')};parents={k:z[k].copy() for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    a,b,tr,va=[indices[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
    if np.intersect1d(tr,va).size or np.intersect1d(a,b).size or not np.array_equal(np.sort(np.r_[a,b]),np.sort(tr)):raise ValueError('Partition')
    if any(len(np.unique(v))!=len(v) or (v<0).any() or (v>=len(x)).any() for v in indices.values()):raise ValueError('Index')
    adapter=load(ROOT/'service_objective/teacher_adapter.py','_leaf_selective_targets');y=adapter.selective_targets(ROOT/'data/dataset.npz',len(x),tr.tolist())
    if not np.isnan(y[va]).all():raise ValueError('Outer targets decoded')
    worker=load(ROOT/'worker_template.py','_leaf_original_worker');phase_reports={};fit_calls=0;expected={**mod.DEFAULTS,'arm':arm}
    def instrument(*args,**kwargs):
        nonlocal fit_calls
        if set(args[0])!={'arm'} or args[0]['arm']!=arm or args[7]!=2026100301:raise ValueError('Fixed config/seed')
        stage='selection' if kwargs.get('selection_y') is not None else 'refit'
        if stage in phase_reports or fit_calls>=2:raise ValueError('Finite twofit allocation')
        if stage=='refit':
            settings=kwargs['selected_settings'];epoch=settings['epochs']
            if isinstance(epoch,bool) or not isinstance(epoch,numbers.Integral) or not 0<=epoch<=200 or any(settings[k]!=expected[k] for k in expected):raise ValueError('Fixed refit recipe')
        fit_calls+=1;start=time.monotonic();before=available_gib();phase_min=before;phase_rss=0.
        def phase_guard():
            nonlocal phase_min,phase_rss
            reserve();phase_min=min(phase_min,available_gib());phase_rss=max(phase_rss,psutil.Process().memory_info().rss/2**30)
        kwargs['callback']=phase_guard;out=mod.fit_predict(*args,**kwargs);phase_guard();epochs=out['curves'][-1]['epoch']
        phase_reports[stage]=dict(seconds=time.monotonic()-start,initial_available_gib=before,minimum_available_gib=phase_min,max_rss_gib=phase_rss,fit_rows=len(args[1]),query_rows=len(args[4]),epochs=epochs,optimizer_steps=epochs*((len(args[1])+127)//128))
        write(folder/(stage+'_curves.json'),dict(curves=out['curves'],selected_settings=out['selected_settings'],diagnostics=out['diagnostics'],phase=phase_reports[stage]));return out
    selected,final=worker.learning_calls(types.SimpleNamespace(fit_predict=instrument),dict(arm=arm),x,y,parents,names,indices,2026100301,callback=reserve)
    if fit_calls!=2 or not np.isnan(y[va]).all():raise ValueError('Budget/outer labels')
    if not np.isfinite(final['prediction']).all() or (final['prediction']<=0).any() or not np.array_equal(final['prediction'][:,0],parents['valid_pred'][:,0]):raise ValueError('Finite/Iron')
    def state_audit(result,rows,stage):
        model=result['model'];prep=mod.Prep(x[rows],names);z=prep.transform(x[rows]);initial=mod.Net(z,expected,2026100301);center=float(np.median(y[rows,1]));scale=max(float(y[rows,1].std()),1e-3)
        flags=dict(prep_fit_only=np.array_equal(model.transform(x[rows]),z),fit_center_scale=model.center==center and model.scale==scale,fit_digest=hashlib.sha256(z.tobytes()).hexdigest()==model.fit_digest,initial_selectors_rebuilt=torch.equal(initial.initial_selectors,model.net.initial_selectors),initial_thresholds_rebuilt=torch.equal(initial.initial_thresholds,model.net.initial_thresholds),initial_leaves_rebuilt=torch.equal(initial.initial_leaf,model.net.initial_leaf))
        if not all(flags.values()):raise ValueError('Own fit reconstruction '+stage)
        model.save(folder/(stage+'_model.pt'));report=dict(checks=flags,prep=jsonable(model.prep.__dict__),center_min=center,scale_min=scale,fit_rows=len(rows),fit_indices=rows.tolist(),initial_weight_logits_zero=True);write(folder/(stage+'_fit_state.json'),report);return report
    fit_states=dict(selection=state_audit(selected,a,'selection'),refit=state_audit(final,tr,'refit'))
    def domain(model,xx,tag):
        diagnostics=model.diagnostics(xx);z=model.transform(xx);route=[];weight=[];member=[]
        with torch.no_grad():
            for start in range(0,len(z),128):reserve();_,r,w,v=model.net(torch.from_numpy(z[start:start+128]));route.append(r.numpy());weight.append(w.numpy());member.append(v.numpy())
        r=np.concatenate(route);w=np.concatenate(weight);v=np.concatenate(member)
        if not ((r==0)|(r==1)).all() or not (r.sum(-1)==1).all() or not np.allclose(w.sum(1),1,atol=1e-6) or not np.isfinite(w).all():raise ValueError('Hard route/probability')
        if arm=='uniform' and not np.array_equal(w,np.full_like(w,1/64)):raise ValueError('Uniform arm drift')
        np.savez(folder/(tag+'_private_routing.npz'),active_leaf=r.argmax(-1),weights=w,member_Time_min=model.center+model.scale*v,leaf_occupancy=r.sum(0));return diagnostics
    domains=dict(selection_fit=domain(selected['model'],x[a],'selection_fit'),selection_inner=domain(selected['model'],x[b],'selection_inner'),refit_fit=domain(final['model'],x[tr],'refit_fit'),refit_outer_features=domain(final['model'],x[va],'refit_outer_features'))
    sys.modules['leaf_competition']=mod
    numeric=load(MODEL_SOURCE/'numeric_contracts.py','_leaf_actual_numeric')
    def numerical(model,xx):
        # No query target; only continuous leaves/weights have true FD.
        net=copy.deepcopy(model.net).double();q=torch.from_numpy(model.transform(xx[:8])).double();report=numeric.checks_on_net(net,q);reserve();return dict(query_target_used=False,rows=len(q),results=report,route_FD_claimed=False)
    backwards=dict(selection_inner=numerical(selected['model'],x[b]),refit_outer_features=numerical(final['model'],x[va]))
    same=mod.Model.load(folder/'refit_model.pt').predict(x[va],parents['valid_pred'])
    if not np.array_equal(same,final['prediction']):raise ValueError('Same cold mismatch')
    np.save(folder/'prediction.npy',final['prediction']);np.save(folder/'outer_X.npy',x[va]);np.save(folder/'outer_parent.npy',parents['valid_pred']);reserve()
    if available_gib()<5.9:raise RuntimeError('DEFERRED_FRESH_CHILD_RAM')
    # Parent waits; fresh load substitutes its CPU worker rather than adding a fit.
    cp=subprocess.run([sys.executable,'-X','utf8','-B',str(pathlib.Path(__file__).resolve()),'--arm',arm,'--cold'],capture_output=True,text=True,encoding='utf-8');write(folder/'COLD_PROCESS.json',dict(returncode=cp.returncode,stdout=cp.stdout,stderr=cp.stderr))
    if cp.returncode or not np.array_equal(np.load(folder/'fresh.npy'),final['prediction']):raise ValueError('Fresh cold mismatch')
    bind_before_import(check_ram=False);reserve();parent_inner=float(np.abs(parents['selection_valid_pred'][:,1]-y[b,1]).mean());inner=float(np.abs(selected['prediction'][:,1]-y[b,1]).mean())
    report=dict(status='ENGINEERING_COMPLETE_LOCAL_ONLY',arm=arm,source_sha256=SOURCE_HASH,source_before_after_equal=True,selected_settings=selected['selected_settings'],selection_W07_inner_min=parent_inner,cold_initial_inner_min=selected['curves'][0]['selection_time_mae_min'],selected_inner_min=inner,selection_curves=selected['curves'],refit_curves=final['curves'],fit_states=fit_states,actual_domains=domains,actual_backward_FD=backwards,phase_reports=phase_reports,same_process_bitwise=True,fresh_process_bitwise=True,Iron_bitwise=True,outer_targets_decoded=False,outer_scored=False,actual_fits=fit_calls,actual_epochs=sum(v['epochs'] for v in phase_reports.values()),min_available_gib=minimum,max_rss_gib=rssmax,seconds=time.monotonic()-tick,core_cap=20,reserved_logical_cores=2,native_threads=1)
    write(folder/'REPORT.json',report);print(json.dumps(dict(status=report['status'],arm=arm,selected_epoch=selected['selected_settings']['epochs'],inner_min=inner)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['uniform','competition'],required=True);p.add_argument('--cold',action='store_true');args=p.parse_args()
    try:main(args.arm,args.cold)
    except Exception as e:write(REPORTS/args.arm/'ERROR.json',dict(status='FAIL_CLOSED_NO_RETRY',error=str(e),traceback=traceback.format_exc(),outer_scored=False));raise
