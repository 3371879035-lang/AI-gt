"""Stdlib source authoring from immutable serving/preprocessing contract."""
import ast,pathlib
H=pathlib.Path(__file__).resolve().parent
old=(H.parent/'after_cubic_depth_feedback/main.py').read_text('utf-8')
prefix=old[:old.index('def basis(')]
start=prefix.index('FIXED=');end=prefix.index('\ndef guard',start)
prefix=prefix[:start]+"FIXED=dict(hidden=64,hidden_layers=3,sort_group_size=2,max_epochs=1025,learning_rate=.001,projection_radius=1.,objective='physical_hard_Time_L1',target_scale='ownfit_MAD')\n"+prefix[end:]
prefix=prefix.replace('Fit-only adaptive knot density and label-free curve transport; deep same-clock control.','Whole-function spectral-ball GroupSort regression, paired unconstrained graph.')
graph='''def group_sort(x):
    return x.reshape(len(x),-1,2).sort(dim=-1).values.reshape_as(x)
class Net(nn.Module):
    def __init__(self,width,arm):
        super().__init__();self.layers=nn.ModuleList([nn.Linear(width,64,dtype=torch.float64),nn.Linear(64,64,dtype=torch.float64),nn.Linear(64,64,dtype=torch.float64),nn.Linear(64,1,dtype=torch.float64)])
        for layer in self.layers:nn.init.zeros_(layer.bias)
        # Both arms have exactly the same feasible initial function.
        self.project(True)
    def forward(self,x):
        for layer in self.layers[:-1]:x=group_sort(layer(x))
        return self.layers[-1](x)[:,0]
    def project(self,apply):
        pre=[];post=[];deltas=[]
        with torch.no_grad():
            for layer in self.layers:
                u,s,vh=torch.linalg.svd(layer.weight,full_matrices=False);rebuilt=(u*s.clamp(max=1.))@vh
                pre.append(float(s.max()));deltas.append(float((rebuilt-layer.weight).norm()) if apply else 0.)
                if apply:layer.weight.copy_(rebuilt)
                post.append(float(torch.linalg.matrix_norm(layer.weight,ord=2)))
        if not np.isfinite(pre+post+deltas).all():raise FloatingPointError('Finite operator projection')
        if apply and max(post)>1+1e-10:raise FloatingPointError('Whole-function operator constraint')
        return dict(pre_operator_norms=pre,post_operator_norms=post,projection_weight_motion=deltas,operator_product=float(np.prod(post)))
    def sensitivity(self,z,scale):
        q=z[:32].detach().clone().requires_grad_(True)
        with torch.enable_grad():g=torch.autograd.grad(self(q).sum(),q)[0]
        n=g.norm(dim=1).detach()
        return dict(encoded_Jacobian_L2_max=float(n.max()),physical_encoded_Jacobian_L2_max_min=float(scale*n.max()),probe_rows=len(q))
def constraint_diagnostics(z,time,scale,seed):
    # Diagnostic only: no query labels, no effect on optimizer/clock/settings.
    ix=np.random.default_rng(seed).permutation(len(z))[:128];a=z.numpy()[ix];t=np.asarray(time)[ix]
    distance=np.sqrt(np.maximum(((a[:,None,:]-a[None,:,:])**2).sum(-1),0));excess=np.abs(t[:,None]-t[None,:])-scale*distance
    i,j=np.triu_indices(len(a),1);values=excess[i,j];order=np.argsort(values)[::-1];used=set();lower=0.;pairs=0
    for k in order:
        if values[k]<=0:break
        if int(i[k]) not in used and int(j[k]) not in used:used.update((int(i[k]),int(j[k])));lower+=float(values[k]);pairs+=1
    return dict(fit_probe_rows=len(ix),pair_violation_fraction=float((values>0).mean()) if len(values) else 0.,disjoint_pair_fit_MAE_lower_bound_min=lower/len(z),disjoint_pairs=pairs,scope='Feasible1-Lipschitz encoded regression with fixed ownfit MAD scale; subset lower bound, not noise floor or hyperparameter selection')
'''
model=old[old.index('class Model:'):old.index('def fit_predict(')]
model=model.replace('adaptive_knot_v1','spectral_groupsort_v1')
fit='''def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    guard(callback)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR refit')
    if set(config)-{'arm'} or config.get('arm','spectral_projected') not in ('unconstrained','spectral_projected'):raise ValueError('Fixed whole-function pair')
    c={**FIXED,'arm':config.get('arm','spectral_projected')};x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<2 or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Positive fit targets')
    if selected_settings is not None:
        if any(selected_settings[k]!=v for k,v in c.items()) or not 0<=selected_settings['epochs']<=1025:raise ValueError('Frozen ownfit settings')
        budget=int(selected_settings['epochs'])
    else:
        if np.asarray(selection_y).shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Inner labels')
        budget=1025
    prep=Prep(x,list(names));z=torch.from_numpy(prep.transform(x));center=float(np.median(y[:,1]));scale=max(float(np.median(abs(y[:,1]-center))),1e-6)
    model=Model(c,prep,center,scale);full=None;chosen=0;best=float('inf');actual_updates=0;gradient_norms=[]
    curves=[dict(epoch=0,fit_time_mae_min=float(abs(np.asarray(parent)[:,1]-y[:,1]).mean()))]
    if selection_y is not None:best=float(abs(np.asarray(query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());curves[0]['selection_time_mae_min']=best
    constraint=constraint_diagnostics(z,y[:,1],scale,int(seed))
    if budget:
        torch.manual_seed(int(seed));net=Net(z.shape[1],c['arm']);initial=copy.deepcopy(net.state_dict());optimizer=torch.optim.Adam(net.parameters(),lr=.001);truth=torch.from_numpy(y[:,1]);work=Model(c,prep,center,scale,net)
        for epoch in range(1,budget+1):
            guard(callback)
            if epoch>1:
                optimizer.zero_grad();raw=center+scale*net(z);loss=(raw.clamp(min=1e-6)-truth).abs().mean()/scale
                if not bool(torch.isfinite(loss)):raise FloatingPointError('Finite objective')
                loss.backward();g=float(nn.utils.clip_grad_norm_(net.parameters(),5.))
                if not np.isfinite(g):raise FloatingPointError('Finite gradient')
                gradient_norms.append(g);optimizer.step();stat=net.project(c['arm']=='spectral_projected');actual_updates=epoch-1
            else:stat=net.project(False)
            with torch.no_grad():
                raw=center+scale*net(z);row=dict(epoch=epoch,optimizer_updates=max(epoch-1,0),fit_time_mae_min=float((raw.clamp(min=1e-6)-truth).abs().mean()),fit_prefloor_min=float(raw.min()),fit_floor_count=int((raw<1e-6).sum()),weight_motion_L2=float(sum((v-initial[k]).square().sum() for k,v in net.state_dict().items()).sqrt()),**stat)
            if epoch in (1,2,budget) or (epoch-1)%64==0:row.update(net.sensitivity(z,scale))
            if selection_y is not None:
                metric=float(abs(work.predict(query_x,query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());row['selection_time_mae_min']=metric
                if metric<best-1e-10:best=metric;chosen=epoch;model=copy.deepcopy(work)
            else:chosen=epoch;model=work
            curves.append(row)
        full=copy.deepcopy(work)
    diagnostics=dict(fit_rows=len(x),optimizer_updates=actual_updates,learned_models_initialized=int(bool(budget)),projection_steps=actual_updates if c['arm']=='spectral_projected' else 0,projection_SVD_rounds=actual_updates+2*int(bool(budget)),learning_operator_SVD_solves=8*(actual_updates+2*int(bool(budget))),total_preclip_gradient_norms=gradient_norms,fit_constraint_diagnostic=constraint,raw_prep_width=z.shape[1],total_trainable_params=0 if not budget else sum(p.numel() for p in full.net.parameters()),physical_encoded_Lipschitz_upper_bound_min=scale if c['arm']=='spectral_projected' else None,bound_scope='Encoded input Euclidean distance, frozen ownfit prep; not global raw physical categorical sensitivity',query_labels_in_fit=False,query_features_in_fit=False,Iron_serving_unchanged=True,parent_Time_in_training=False,fit_only_supervision=True,cap_exhausted=actual_updates==1024,convergence_proved=False,full_author_reproduction=False,objective='Positive-clipped physical hard Time L1 / ownfit MAD; no auxiliary penalties')
    return dict(model=model,learned_model=full,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':chosen},curves=curves,diagnostics=diagnostics)
'''
source=prefix+graph+model+fit;ast.parse(source);(H/'main.py').write_text(source,'utf-8');print('Authored main.py only; no imports/fits')
