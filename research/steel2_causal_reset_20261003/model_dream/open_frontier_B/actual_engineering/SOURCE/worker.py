from common import *
import argparse,copy,numbers,subprocess,traceback,types

def main(arm,cold=False):
    if arm not in ('raw','potential'):raise ValueError('Unknown arm')
    gate,preimport=bind_before_import()
    import numpy as np,torch,psutil
    torch.set_num_threads(1)
    mod=load(MODEL_SOURCE/'hodge_transport.py','_transport_engineering')
    folder=REPORTS/arm;folder.mkdir(parents=True,exist_ok=True)
    minimum=preimport;rssmax=0.;tick=time.monotonic();last=tick
    def reserve():
        nonlocal minimum,rssmax,last
        if (ROOT/'STOP').exists() or (HERE/'STOP').exists():raise RuntimeError('Explicit stop for owned engineering task')
        minimum=min(minimum,available_gib());rssmax=max(rssmax,psutil.Process().memory_info().rss/2**30)
        if minimum<5:raise MemoryError('5GiB reserve crossed')
        if time.monotonic()-last>=45:
            last=time.monotonic();print(json.dumps(dict(arm=arm,alive_seconds=last-tick,min_available_gib=minimum)),flush=True)
    if cold:
        m=mod.Model.load(folder/'refit_model.pt');x=np.load(folder/'outer_X.npy');parent=np.load(folder/'outer_parent.npy');pred=m.predict(x,parent);reserve();np.save(folder/'fresh.npy',pred)
        write(folder/'FRESH_RESOURCE.json',dict(preimport_available_gib=preimport,min_available_gib=minimum,max_rss_gib=rssmax,seconds=time.monotonic()-tick));return
    # No rerun can silently consume another fit allocation.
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
    if any(len(np.unique(v))!=len(v) or (v<0).any() or (v>=len(x)).any() for v in indices.values()):raise ValueError('Invalid index')
    adapter=load(ROOT/'service_objective/teacher_adapter.py','_transport_targets');y=adapter.selective_targets(ROOT/'data/dataset.npz',len(x),tr.tolist())
    if not np.isnan(y[va]).all():raise ValueError('Outer target decoded')
    worker=load(ROOT/'worker_template.py','_transport_original_worker');phase_reports={};fit_calls=0
    expected={**mod.DEFAULTS,'arm':arm}
    def instrument(*args,**kwargs):
        nonlocal fit_calls
        if set(args[0])!={'arm'} or args[0]['arm']!=arm or args[7]!=2026100301:raise ValueError('Mechanical config/seed guard')
        stage='selection' if kwargs.get('selection_y') is not None else 'refit'
        if stage in phase_reports or fit_calls>=2:raise ValueError('Finite twofit guard')
        if stage=='refit':
            settings=kwargs['selected_settings'];epoch=settings['epochs']
            if isinstance(epoch,bool) or not isinstance(epoch,numbers.Integral) or not 0<=epoch<=120:raise ValueError('Mechanical epoch guard')
            if any(settings[k]!=expected[k] for k in expected):raise ValueError('Mechanical fixed recipe guard')
        fit_calls+=1;ptick=time.monotonic();before=available_gib();phase_min=before;phase_rss=0.
        def phase_guard():
            nonlocal phase_min,phase_rss
            reserve();phase_min=min(phase_min,available_gib());phase_rss=max(phase_rss,psutil.Process().memory_info().rss/2**30)
        kwargs['callback']=phase_guard;out=mod.fit_predict(*args,**kwargs);phase_guard()
        phase_reports[stage]=dict(seconds=time.monotonic()-ptick,initial_available_gib=before,minimum_available_gib=phase_min,max_rss_gib=phase_rss,fit_rows=len(args[1]),query_rows=len(args[4]),epochs=out['curves'][-1]['epoch'],optimizer_steps=out['curves'][-1]['epoch']*((len(args[1])+63)//64))
        write(folder/(stage+'_curves.json'),dict(curves=out['curves'],selected_settings=out['selected_settings'],diagnostics=out['diagnostics'],phase=phase_reports[stage]));return out
    selected,final=worker.learning_calls(types.SimpleNamespace(fit_predict=instrument),dict(arm=arm),x,y,parents,names,indices,2026100301,callback=reserve)
    if fit_calls!=2 or not np.isnan(y[va]).all():raise ValueError('Fit budget/target scope')
    if not np.isfinite(final['prediction']).all() or not np.array_equal(final['prediction'][:,0],parents['valid_pred'][:,0]):raise ValueError('Finite/Iron')
    def state_audit(result,rows,stage):
        m=result['model'];fitx=x[rows];fity=y[rows];z=m.transform(fitx);anchors=mod.landmarks(z,64);center=float(np.median(fity[:,1]));scale=max(float(np.std(fity[:,1])),1e-3);label=((fity[:,1]-center)/scale).astype(np.float32)
        centered=z-z.mean(0);target=label-label.mean();linear=np.linalg.solve(centered.T.astype(float)@centered+.01*np.eye(z.shape[1]),centered.T.astype(float)@target)
        flags=dict(fit_landmarks_rebuilt=np.array_equal(m.anchor_idx,anchors),fit_support_X=np.array_equal(m.memory,z[anchors]),fit_support_Time=np.array_equal(m.labels,label[anchors]),fit_center_scale=m.center==center and m.scale==scale,fit_linear_rebuilt=np.array_equal(m.initial_linear,linear))
        if not all(flags.values()):raise ValueError('Fit reconstruction '+stage)
        m.save(folder/(stage+'_model.pt'));np.save(folder/(stage+'_anchors_fitlocal.npy'),anchors);np.save(folder/(stage+'_anchors_global.npy'),rows[anchors]);np.save(folder/(stage+'_support_X.npy'),m.memory);np.save(folder/(stage+'_support_Time_normalized.npy'),m.labels)
        report=dict(checks=flags,prep=jsonable(m.prep.__dict__),center_min=center,scale_min=scale,initial_linear=linear.tolist(),anchor_rows=len(anchors),anchor_global_indices=rows[anchors].tolist())
        write(folder/(stage+'_fit_state.json'),report);return report
    selection_state=state_audit(selected,a,'selection');refit_state=state_audit(final,tr,'refit')
    def domain_diagnostics(m,xx,exclude=None):
        z=m.transform(xx);m.net.eval();cycle_max=0.;cycle_sum=0.;cycle_count=0;counts=dict(rows=len(xx),clamped=0,floored=0,masked_own=0);cdfmax=0.;densitymin=float('inf');recmax=0.;selfmax=0.;spreads=[]
        with torch.no_grad():
            memory=torch.from_numpy(m.memory);labels=torch.from_numpy(m.labels)
            for start in range(0,len(xx),64):
                reserve();q=torch.from_numpy(z[start:start+64]);ex=None if exclude is None else torch.tensor(exclude[start:start+64],dtype=torch.long);pred,w,loc=m.net(q,memory,labels,ex)
                if ex is not None:
                    owned=ex>=0
                    if owned.any():
                        if not bool((w[torch.arange(len(q))[owned],ex[owned]]==0).all()):raise ValueError('Own support leakage')
                        counts['masked_own']+=int(owned.sum())
                f=torch.sigmoid((pred[:,None]-loc)/.25);density=(w*f*(1-f)/.25).sum(1);cdfmax=max(cdfmax,float(((w*f).sum(1)-.5).abs().max()));densitymin=min(densitymin,float(density.min()));counts['floored']+=int((density<1e-7).sum());counts['clamped']+=int((m.center+m.scale*pred<1e-6).sum());spreads.extend((loc.std(1)*m.scale).tolist());u,field=m.net.anchor_potential(memory);anchor_edges=field if arm=='raw' else u[:,None]-u[None,:];query_edges=m.net.location_transport(q,memory);j=torch.arange(len(memory));nextj=(j+1)%len(memory);cycles=(query_edges+anchor_edges[j,nextj][None,:]-query_edges[:,nextj])*m.scale;cycle_max=max(cycle_max,float(cycles.abs().max()));cycle_sum+=float(cycles.abs().sum());cycle_count+=cycles.numel()
                aa=q[:,None,:].expand(-1,len(memory),-1);bb=memory[None,:,:].expand(len(q),-1,-1);forward=m.net.transport(aa,bb);reverse=m.net.transport(bb,aa);recmax=max(recmax,float((forward+reverse).abs().max()*m.scale));selfmax=max(selfmax,float(m.net.transport(q,q).abs().max()*m.scale));reserve()
        if cdfmax>1e-5 or not np.isfinite(densitymin):raise ValueError('CDF/density numerical gate')
        if recmax!=0 or selfmax!=0:raise ValueError('Underlying reciprocal identity failure')
        if arm=='potential' and cycle_max>1e-3:raise ValueError('Served potential cycle closure failure')
        return dict(served_cycle_max_min=cycle_max,served_cycle_mean_min=cycle_sum/max(1,cycle_count),**counts,max_CDF_residual=cdfmax,min_median_density=densitymin,density_floor_fraction=counts['floored']/max(1,len(xx)),positivity_clamp_fraction=counts['clamped']/max(1,len(xx)),max_reciprocity_error_min=recmax,max_self_identity_error_min=selfmax,mean_transported_support_spread_min=float(np.mean(spreads)))
    def positions(m,n):
        z=np.full(n,-1,dtype=int);z[m.anchor_idx]=np.arange(len(m.anchor_idx));return z
    domains=dict(selection_fit=domain_diagnostics(selected['model'],x[a],positions(selected['model'],len(a))),selection_inner=domain_diagnostics(selected['model'],x[b]),refit_fit=domain_diagnostics(final['model'],x[tr],positions(final['model'],len(tr))),refit_outer_features=domain_diagnostics(final['model'],x[va]))
    if domains['selection_fit']['masked_own']!=len(selected['model'].anchor_idx) or domains['refit_fit']['masked_own']!=len(final['model'].anchor_idx):raise ValueError('Real nonself coverage')
    def actual_fd(m,xx):
        # No target is used: differentiate served prediction mean on real X.
        net=copy.deepcopy(m.net).double();q=torch.from_numpy(m.transform(xx[:4])).double();memory=torch.from_numpy(m.memory).double();labels=torch.from_numpy(m.labels).double()
        def scalar():return (m.center+m.scale*net(q,memory,labels)[0]).clamp_min(1e-6).mean()
        net.zero_grad();value=scalar();value.backward();parameter=max(list(net.parameters()),key=lambda v:float(v.grad.abs().max()) if v.grad is not None else -1);j=int(parameter.grad.abs().argmax());analytic=float(parameter.grad.flatten()[j]);epsilon=1e-5
        with torch.no_grad():old=float(parameter.flatten()[j]);parameter.flatten()[j]=old+epsilon
        plus=float(scalar().detach())
        with torch.no_grad():parameter.flatten()[j]=old-epsilon
        minus=float(scalar().detach())
        numeric=(plus-minus)/(2*epsilon);error=abs(analytic-numeric);tolerance=1e-4+2e-3*abs(analytic)
        if not np.isfinite([analytic,numeric]).all() or error>tolerance:raise ValueError('Actual served backward FD failure')
        return dict(query_target_used=False,rows=min(4,len(xx)),double_precision_same_state=True,epsilon=epsilon,analytic=analytic,finite_difference=numeric,error=error,tolerance=tolerance,passed=True)
    backwards=dict(selection_inner=actual_fd(selected['model'],x[b]),refit_outer_features=actual_fd(final['model'],x[va]))
    same=mod.Model.load(folder/'refit_model.pt').predict(x[va],parents['valid_pred'])
    if not np.array_equal(same,final['prediction']):raise ValueError('Same-process cold mismatch')
    np.save(folder/'prediction.npy',final['prediction']);np.save(folder/'outer_X.npy',x[va]);np.save(folder/'outer_parent.npy',parents['valid_pred']);reserve()
    if available_gib()<5.9:raise RuntimeError('DEFERRED_FRESH_CHILD_RAM')
    cp=subprocess.run([sys.executable,'-X','utf8','-B',str(pathlib.Path(__file__).resolve()),'--arm',arm,'--cold'],capture_output=True,text=True,encoding='utf-8');write(folder/'COLD_PROCESS.json',dict(returncode=cp.returncode,stdout=cp.stdout,stderr=cp.stderr))
    if cp.returncode or not np.array_equal(np.load(folder/'fresh.npy'),final['prediction']):raise ValueError('Fresh-process cold mismatch '+cp.stderr)
    # Verify all source/input hashes again; no new heavy imports are required.
    bind_before_import(check_ram=False);reserve();epoch=selected['selected_settings']['epochs'];curves=selected['curves'];parent_inner=float(np.abs(parents['selection_valid_pred'][:,1]-y[b,1]).mean());chosen=next(v['selection_time_mae_min'] for v in curves if v['epoch']==epoch)
    report=dict(status='ONE_ARM_ENGINEERING_PASS_PENDING_ROOT_REVIEW',local_only=True,all_development_reused=True,source_sha256=SOURCE_HASH,input_hashes=INPUTS,seed=2026100301,arm=arm,actual_fits=fit_calls,maximum_fits=2,maximum_epochs=240,outer_targets_decoded=False,outer_scored=False,selection_W07_inner_min=parent_inner,cold_initial_inner_min=curves[0]['selection_time_mae_min'],selected_inner_min=chosen,selected_settings=selected['selected_settings'],selection_curves=curves,refit_curves=final['curves'],selection_diagnostics=selected['diagnostics'],refit_diagnostics=final['diagnostics'],stage_state=dict(selection=selection_state,refit=refit_state),actual_domains=domains,actual_backward_FD=backwards,raw_served_cycle_violation=any(d['served_cycle_max_min']>1e-3 for d in domains.values()) if arm=='raw' else False,phase_reports=phase_reports,same_process_bitwise=True,fresh_process_bitwise=True,Iron_bitwise=True,model_sha256=sha(folder/'refit_model.pt'),prediction_sha256=sha(folder/'prediction.npy'),preimport_available_gib=preimport,min_available_gib=minimum,max_rss_gib=rssmax,seconds=time.monotonic()-tick)
    write(folder/'REPORT.json',report);write(HERE/'COMPACT'/(arm+'.json'),{k:report[k] for k in ('status','arm','actual_fits','selected_settings','selection_W07_inner_min','cold_initial_inner_min','selected_inner_min','actual_domains','actual_backward_FD','phase_reports','same_process_bitwise','fresh_process_bitwise','Iron_bitwise','outer_targets_decoded','outer_scored','min_available_gib','max_rss_gib','seconds')});print(json.dumps(dict(arm=arm,epoch=epoch,inner=chosen,seconds=report['seconds'])),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['raw','potential'],required=True);parser.add_argument('--cold',action='store_true');args=parser.parse_args()
    try:main(args.arm,args.cold)
    except Exception as e:write(REPORTS/args.arm/'ERROR.json',dict(status='FAIL_CLOSED_NO_OUTER_SCORE',error=str(e),traceback=traceback.format_exc()));raise
