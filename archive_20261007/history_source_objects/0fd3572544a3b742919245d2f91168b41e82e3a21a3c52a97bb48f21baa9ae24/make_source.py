import pathlib,hashlib,ast
P=pathlib.Path(__file__).resolve().parent;old=P.parent/'after_symbolic_topology_feedback/main.py';s=old.read_text('utf-8')
assert hashlib.sha256(old.read_bytes()).hexdigest()=='6431b1c01d5a0d7486cbc7e79102e2d0c47f27bf42bab06a9e734a0d7a2518b1'
s=s.replace('Cubic edge-function learning versus zero frozen first-layer splines.','Fit-only adaptive knot density and label-free curve transport; deep same-clock control.')
s=s.replace("max_epochs=121,learning_rate=.01","max_epochs=1601,learning_rate=.01,warm_updates=120,regrid_interval=200,grid_eps=.02,anchor_points=257,stationarity_min_updates=480,stationarity_window=200,stationarity_fit_relative=.0005,stationarity_gradient=.001")
s=s.replace('knots[:-1]','knots[...,:-1]').replace('knots[1:]','knots[...,1:]').replace('knots[:n]','knots[...,:n]').replace('knots[degree:degree+n]','knots[...,degree:degree+n]').replace('knots[degree+1:degree+1+n]','knots[...,degree+1:degree+1+n]').replace('knots[1:1+n]','knots[...,1:1+n]')
s=s.replace("torch.linspace(-2.2,2.2,12,dtype=torch.float64));self.base", "torch.linspace(-2.2,2.2,12,dtype=torch.float64).repeat(inp,1));self.base")
s=s.replace("self.first.coef.requires_grad_(arm=='learned_edges')","self.first.coef.requires_grad_(True)")
s=s.replace("('zero_edges','learned_edges')","('uniform_transport','adaptive_transport')").replace("config.get('arm','learned_edges')","config.get('arm','adaptive_transport')")
s=s.replace('<=121','<=1601').replace('budget=121','budget=1601').replace("c['arm']=='learned_edges'","True")
s=s.replace("schema='edge_spline_v1'","schema='adaptive_knot_v1'").replace("s['schema']!='edge_spline_v1'","s['schema']!='adaptive_knot_v1'")
where=s.index('class Model:')
extra='''def relocated_knots(values):
    # Fit-only empirical density, fixed endpoint domain and strictly positive gaps.
    inner=torch.quantile(values.detach(),torch.tensor([.2,.4,.6,.8],dtype=torch.float64),dim=0).T
    uniform=torch.tensor([-.6,-.2,.2,.6],dtype=torch.float64)
    breaks=torch.cat((torch.full((values.shape[1],1),-1.,dtype=torch.float64),.98*inner+.02*uniform,torch.full((values.shape[1],1),1.,dtype=torch.float64)),1)
    left=breaks[:,0:1]-torch.tensor([3.,2.,1.],dtype=torch.float64)*(breaks[:,1:2]-breaks[:,0:1])
    right=breaks[:,-1:]+torch.tensor([1.,2.,3.],dtype=torch.float64)*(breaks[:,-1:]-breaks[:,-2:-1])
    knots=torch.cat((left,breaks,right),1)
    if not bool((knots.diff(dim=1)>0).all()):raise FloatingPointError('Strict knot order')
    return knots
def transport_layer(layer,values,adaptive):
    anchors=torch.linspace(-1,1,257,dtype=torch.float64)[:,None].repeat(1,values.shape[1]);oldknots=layer.knots.clone()
    newknots=relocated_knots(values) if adaptive else torch.linspace(-2.2,2.2,12,dtype=torch.float64).repeat(values.shape[1],1)
    before=basis(anchors,oldknots);after=basis(anchors,newknots);target=torch.einsum('nik,iok->nio',before,layer.coef.detach())
    rebuilt=[]
    for j in range(values.shape[1]):rebuilt.append(np.linalg.lstsq(after[:,j,:].numpy(),target[:,j,:].numpy(),rcond=1e-12)[0].T)
    coef=torch.tensor(np.stack(rebuilt),dtype=torch.float64);error=torch.einsum('nik,iok->nio',after,coef)-target
    layer.knots.copy_(newknots);layer.coef.copy_(coef)
    return dict(knot_shift_max=float((newknots-oldknots).abs().max()),anchor_curve_error_max=float(error.abs().max()),anchor_curve_error_RMS=float(error.square().mean().sqrt()),minimum_knot_gap=float(newknots.diff(dim=1).min()),knots_sha256=hashlib.sha256(newknots.numpy().astype('<f8').tobytes()).hexdigest())
def transport_net(net,z,adaptive,optimizer,center,scale):
    with torch.no_grad():
        before=center+scale*net(z);first=transport_layer(net.first,z,adaptive)
        hidden=torch.tanh(net.first(z)/np.sqrt(z.shape[1]));last=transport_layer(net.last,hidden,adaptive);after=center+scale*net(z)
    # Coefficient coordinates changed: reset their moments identically in both arms.
    optimizer.state.pop(net.first.coef,None);optimizer.state.pop(net.last.coef,None)
    return dict(first=first,last=last,fit_Time_jump_MAE_min=float((after-before).abs().mean()),fit_Time_jump_max_min=float((after-before).abs().max()),optimizer_spline_moments_reset=True,query_population_used=False,official_targets_used_in_transport=False)
def empirical_stationarity(curves,grad):
    if len(grad)<480 or len(curves)<201:return False
    fit=np.asarray([r['fit_time_mae_min'] for r in curves[-200:]],float)
    return bool((fit.max()-fit.min())/max(abs(float(fit.mean())),1e-6)<=.0005 and np.mean(grad[-200:])<=.001)
'''
s=s[:where]+extra+s[where:]
s=s.replace("grad=[];curves=", "grad=[];transport_trace=[];stationarity_reached=False;actual_updates=0;curves=")
s=s.replace('# epoch1 is the identical cold function; epochs2..121 are120 updates.','# epoch1 cold; up to1600 updates, common first120, then8 fixed regrids.')
s=s.replace("            if epoch>1:\n                optimizer.zero_grad();", "            if epoch>1:\n                update=epoch-1\n                if update>=121 and (update-121)%200==0:\n                    transported=transport_net(net,z,c['arm']=='adaptive_transport',optimizer,center,scale);transport_trace.append(dict(update=update,**transported))\n                optimizer.zero_grad();")
s=s.replace("grad.append(g);nn.utils.clip_grad_norm_(net.parameters(),5.);optimizer.step()", "total_grad=float(nn.utils.clip_grad_norm_(net.parameters(),5.));grad.append(total_grad);optimizer.step();actual_updates=epoch-1")
s=s.replace("        full=copy.deepcopy(work)", "            if selection_y is not None and empirical_stationarity(curves,grad):stationarity_reached=True;break\n        full=copy.deepcopy(work)")
s=s.replace("optimizer_updates=max(budget-1,0)", "optimizer_updates=actual_updates")
s=s.replace("first_edge_gradient_norms=grad", "total_preclip_gradient_norms=grad,knot_transport_trace=transport_trace,empirical_stationarity_reached=stationarity_reached,convergence_proved=False,cap_exhausted=bool(budget and actual_updates==1600)")
ast.parse(s);(P/'main.py').write_text(s,'utf-8');print(hashlib.sha256(s.encode()).hexdigest())
