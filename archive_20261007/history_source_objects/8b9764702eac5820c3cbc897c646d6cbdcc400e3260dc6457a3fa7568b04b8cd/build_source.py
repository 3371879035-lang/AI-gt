from pathlib import Path
import json,hashlib,ast
O=Path(__file__).resolve().parent;H=O/'adapter';H.mkdir(exist_ok=True);R=O.parents[1];F=O.parent/'frozen_cross_moment_fccea6af28bc';B=O.parent/'frozen_latent_pool_4625761bb856'
s=(B/'source.py').read_text(encoding='utf-8-sig')
s=s.replace('Author-TabR-inspired aggregation-order intervention; from scratch, CPU only.','Training-only physical Time companion on pooled context; source-only, owned DSN-inspired adaptation.')
s=s.replace('class AggregationOrderNet(nn.Module):','class PhysicalCompanionNet(nn.Module):').replace('pool_before_decode=True','auxiliary_shared_gradient=False').replace('self.pool_before_decode = bool(pool_before_decode)','self.auxiliary_shared_gradient = bool(auxiliary_shared_gradient)')
s=s.replace('        nn.init.zeros_(self.decoder[-1].bias)','        nn.init.zeros_(self.decoder[-1].bias)\n        # Constructed after all original primary modules; original shared RNG initialization retained.\n        self.companion = nn.Linear(width, 1)')
s=s.replace('exclude=None, return_trace=False','exclude=None, return_trace=False, return_aux=False')
a=s.index('        if self.pool_before_decode:');s=s[:a]+'''        latent = zq + (weights[:, :, None] * values).sum(1)
        prediction = self.decoder(latent)
        # Auxiliary readout is never used in serving. The only paired intervention
        # is whether its training gradient enters the shared latent graph.
        auxiliary = None
        if return_aux:
            auxiliary = self.companion(latent if self.auxiliary_shared_gradient else latent.detach())
        trace = dict(indices=indices, weights=weights, values=values, latent=latent)
        if return_trace:
            return (prediction, auxiliary, trace) if return_aux else (prediction, trace)
        return (prediction, auxiliary) if return_aux else prediction


def physical_losses(primary, auxiliary, fit_truth_time, fit_parent_time, fit_center, fit_scale, fit_mean_time):
    """Only current-fit minibatch truth/parent; caller never passes query targets.

    Both components are physical minute L1 divided by the same positive
    current-fit mean Time. Fixed coefficient1; detached control still trains
    its identical companion head with this same target and objective value.
    """
    if fit_mean_time <= 0 or fit_scale <= 0:raise ValueError('Positive own-fit scales required')
    served = (fit_parent_time + fit_scale * primary[:, 0].to(torch.float64)).clamp_min(1e-6)
    companion = (fit_center + fit_scale * auxiliary[:, 0].to(torch.float64)).clamp_min(1e-6)
    main_loss = (served - fit_truth_time).abs().mean() / fit_mean_time
    auxiliary_loss = (companion - fit_truth_time).abs().mean() / fit_mean_time
    return main_loss, auxiliary_loss
'''
s=s.replace("# and both query/support keys retain gradients, as in author's graph.","# and both query/support keys retain gradients in this owned adaptation.")
ast.parse(s);(O/'source.py').write_text(s,encoding='utf-8')
s=(B/'adapter/main.py').read_text(encoding='utf-8-sig').replace('frozen aggregation-order graph','physical-companion pooled graph')
s=s.replace("'_aggregation_order_graph'","'_physical_companion_graph'").replace("arm='pool_then_decode'","arm='detached_companion'").replace("('decode_then_pool','pool_then_decode')","('detached_companion','shared_companion')").replace('g.AggregationOrderNet','g.PhysicalCompanionNet').replace("['arm']=='pool_then_decode'","['arm']=='shared_companion'")
s=s.replace("if free()<5:raise MemoryError('Runtime reserve5GiB')","if free()<5:raise MemoryError('Runtime reserve5GiB')\n    h=pathlib.Path(__file__).resolve().parent\n    if (h/'STOP').exists() or (h.parent.parents[1]/'STOP').exists():raise RuntimeError('Owned STOP')")
s=s.replace('def digest(net):', '''def validated_config(config):
    if set(config)!=set(DEFAULTS):raise ValueError('Exact serialized config fields required')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('detached_companion','shared_companion'):raise ValueError('Arm')
    if any(c[k]!=DEFAULTS[k] for k in DEFAULTS if k!='arm'):raise ValueError('Frozen recipe changed')
    return c

def digest(net):''')
s=s.replace("c={**DEFAULTS,**config}\n    if c['arm'] not in ('detached_companion','shared_companion'):raise ValueError('Arm')\n    if any(c[k]!=DEFAULTS[k] for k in DEFAULTS if k!='arm'):raise ValueError('Frozen recipe changed')\n    if int(seed)","c=validated_config({**DEFAULTS,**config})\n    if isinstance(seed,bool) or int(seed)!=seed:raise ValueError('Integer seed required')\n    if int(seed)")
s=s.replace("if not 0<=int(selected_settings['epochs'])<=180:raise ValueError('Refit cap')","if isinstance(selected_settings['epochs'],bool) or int(selected_settings['epochs'])!=selected_settings['epochs'] or not 0<=int(selected_settings['epochs'])<=180:raise ValueError('Refit cap')")
s=s.replace("prep=Prep.__new__(Prep);prep.__dict__.update(v['prep']);net=", "c=validated_config(v['config'])\n        if isinstance(v['epoch'],bool) or int(v['epoch'])!=v['epoch'] or not 0<=int(v['epoch'])<=180:raise ValueError('Cold epoch cap')\n        prep=Prep.__new__(Prep);prep.__dict__.update(v['prep']);net=")
s=s.replace("('encoder','key','label','transfer','decoder')","('encoder','key','label','transfer','decoder','companion')")
s=s.replace('max_grad=0.;orders=[]','max_grad=0.;orders=[];gradient_route=[];auxiliary_gradient_probe_vjps=0')
needle="output=net(tx[idx],tx,tl,torch.from_numpy(mask))[:,0].to(torch.float64);served=(origin[idx]+scale*output).clamp_min(1e-6);loss=(served-truth[idx]).abs().mean()/float(y[:,1].mean())"
replacement="""primary,auxiliary=net(tx[idx],tx,tl,torch.from_numpy(mask),return_aux=True)
            main_loss,auxiliary_loss=g.physical_losses(primary,auxiliary,truth[idx],origin[idx],center,scale,float(y[:,1].mean()))
            loss=main_loss+auxiliary_loss
            if start==0:
                shared=[p for n,p in net.named_parameters() if n.split('.')[0] in ('encoder','key','label','transfer')]
                gm=torch.autograd.grad(main_loss,shared,retain_graph=True,allow_unused=True)
                ga=torch.autograd.grad(auxiliary_loss,shared,retain_graph=True,allow_unused=True)
                gm=torch.cat([(torch.zeros_like(p) if v is None else v).detach().flatten() for p,v in zip(shared,gm)])
                ga=torch.cat([(torch.zeros_like(p) if v is None else v).detach().flatten() for p,v in zip(shared,ga)])
                nm=float(gm.norm());na=float(ga.norm());den=nm*na
                gradient_route.append(dict(epoch=epoch+1,primary_shared_L2=nm,companion_shared_L2=na,cosine=None if den==0 else float(torch.dot(gm,ga))/den,primary_physical_loss=float(main_loss.detach()),companion_physical_loss=float(auxiliary_loss.detach()),detached=c['arm']=='detached_companion'))
                auxiliary_gradient_probe_vjps+=2
                if auxiliary_gradient_probe_vjps>360:raise ValueError('Perfit extra diagnostic VJP cap')"""
assert needle in s;s=s.replace(needle,replacement)
a=s.index('    with torch.no_grad():\n        probe=');b=s.index('    return dict(model=model',a);s=s[:a]+s[b:]
s=s.replace('terminal_shared_parameter_aggregation_order_gap_min=gap,','')
s=s.replace('selected_terminal_parameter_distance=nonzero))',"selected_terminal_parameter_distance=nonzero,gradient_route_first_minibatch=gradient_route,extra_gradient_probe_vjps=auxiliary_gradient_probe_vjps,auxiliary_shared_gradient=c['arm']=='shared_companion',auxiliary_loss_weight=1.,auxiliary_target='ownfit raw physical Time',auxiliary_served=False))")
ast.parse(s);(H/'main.py').write_text(s,encoding='utf-8')
for name in ['resource_guard.py','cold_attempts.py','execution_mutex.py']:(H/name).write_bytes((F/'adapter'/name).read_bytes())
s=(F/'adapter/run.py').read_text(encoding='utf-8-sig').replace('Root-gated cross-moment pilot helper; original v3 execution ancestry retained.','Root-gated physical-companion helper; bounded parallel fits then sequential zero-fit cold.')
s=s.replace("'masked_cross_moment'","'detached_companion'").replace("'active_cross_moment'","'shared_companion'")
s=s.replace("'adapter/GENERATED_REPLAY_REPORT.json','adapter/ANCESTRY_BINDINGS.json','engineering/TENSOR_CONTRACT_REPORT.json'","'adapter/GENERATED_REPORT.json','HISTORY_BINDINGS.json','GENERATED_CONTRACTS.json'")
a=s.index('def fixed_probe_diagnostics(');b=s.index('def persist_stage(',a)
s=s[:a]+'''def fixed_probe_diagnostics(module,model,fit_x):
    # Fit-X/support labels only, fixed parameters/normalizer; no target metrics.
    torch=module.torch;net=model.net;net.eval();n=min(8,len(fit_x));q=torch.from_numpy(model.prep.transform(fit_x[:n]));memory=torch.from_numpy(model.memory);labels=torch.from_numpy(model.labels);mask=torch.arange(len(memory))[None,:]==torch.arange(n)[:,None]
    original_flag=net.auxiliary_shared_gradient;original_transfer=net.transfer.forward;original_label=net.label.forward
    def gap(a,b):return dict(mean_abs_min=float((a-b).abs().mean())*model.scale,max_abs_min=float((a-b).abs().max())*model.scale)
    try:
        with torch.no_grad():
            baseline=net(q,memory,labels,mask);net.auxiliary_shared_gradient=not original_flag;toggle=net(q,memory,labels,mask);net.auxiliary_shared_gradient=original_flag
            permuted=net(q,memory,labels.flip(0),mask)
            net.transfer.forward=lambda v:torch.zeros_like(v);no_transfer=net(q,memory,labels,mask)
            net.label.forward=lambda v:torch.zeros((*v.shape[:-1],net.label.out_features),dtype=v.dtype,device=v.device);query_only=net(q,memory,labels,mask)
    finally:
        net.auxiliary_shared_gradient=original_flag;net.transfer.forward=original_transfer;net.label.forward=original_label
    return dict(epoch=model.epoch,fit_probe_rows=n,fit_support_rows=len(memory),fixed_parameters=True,fixed_normalizer=True,fit_support_self_excluded=True,training_detach_flag_serving_toggle=gap(baseline,toggle),legal_fit_label_reverse_permutation=gap(baseline,permuted),zero_transfer=gap(baseline,no_transfer),zero_label_transfer_query_bypass=gap(baseline,query_only),no_additional_fit=True,no_query_labels=True,no_checkpoint_reselection=True,scope='Companion is training-only; toggle serving gap must zero. Association reversal changes weighted marginals; reliance, not accuracy/causal benefit.')
''' +s[b:]
s=s.replace('def actual_arm(arm):','def actual_arm(arm,finalize_cold=True):')
needle="        state['phase']='cold';cold=finish_cold(module,directory,guard);gate();import psutil"
replacement="""        if not finalize_cold:
            verify_persisted(directory);gate();import psutil
            process=psutil.Process();write(directory/'FIT_ONLY_REPORT.json',dict(status='FITS_PERSISTED_COLD_NOT_ATTEMPTED',actual_passes=count,optimizer_updates=steps,seconds=time.monotonic()-start,peak_rss_gib=getattr(process.memory_info(),'peak_wset',process.memory_info().rss)/2**30,resources=guard.report(),identity=identity(),automatic_fit_retry=False))
            state['phase']='fit_complete_return';return
        state['phase']='cold';cold=finish_cold(module,directory,guard);gate();import psutil"""
assert needle in s;s=s.replace(needle,replacement)
s=s.replace("str(H/'run.py'),'--arm',arm","str(H/'run.py'),'--fit-arm',arm")
needle="    reports=[]\n    for arm in ('detached_companion','shared_companion'):"
replacement="""    # Both finite fitting children must have exited before any cold-finalization child.
    # No fits are repeated: --resume-cold requires original worker exit/persisted receipts.
    if not pending and len(results)==2 and all(v['exit_code']==0 for v in results.values()):
        for arm in ('detached_companion','shared_companion'):
            try:
                gate();guard.admission(additional=1,minimum_gib=5.9)
                cmd=[sys.executable,'-X','utf8','-B',str(H/'run.py'),'--resume-cold',arm]
                child=subprocess.Popen(cmd,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));launch_receipt(child,cmd,H/(arm+'_COLD_FINALIZATION_LAUNCH.json'));results[arm]['cold_exit_code']=child.wait()
                if results[arm]['cold_exit_code']!=0:break
            except resources.ResourceDeferred:
                results[arm]['cold_deferred_before_launch']=True;break
    reports=[]
    for arm in ('detached_companion','shared_companion'):"""
assert needle in s;s=s.replace(needle,replacement)
s=s.replace("all(v['exit_code']==0 for v in results.values());write(H/'PAIR_REPORT.json'", "all(v['exit_code']==0 and v.get('cold_exit_code')==0 for v in results.values());write(H/'PAIR_REPORT.json'")
s=s.replace("    if len(sys.argv)==3 and sys.argv[1]=='--arm'", "    if len(sys.argv)==3 and sys.argv[1]=='--fit-arm' and sys.argv[2] in ('detached_companion','shared_companion'):actual_arm(sys.argv[2],finalize_cold=False);return\n    if len(sys.argv)==3 and sys.argv[1]=='--arm'")
ast.parse(s);(H/'run.py').write_text(s,encoding='utf-8')
# No scientific recipe/shape changed by runtime split; no gate created.
print(json.dumps(dict(graph=hashlib.sha256((O/'source.py').read_bytes()).hexdigest(),main=hashlib.sha256((H/'main.py').read_bytes()).hexdigest(),run=hashlib.sha256((H/'run.py').read_bytes()).hexdigest(),actual_fits=0),indent=2))
