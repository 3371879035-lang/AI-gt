"""D1 fixed-proposer protocol, bounded old-worker selection/refit interface.

No training at import. Real execution requires a separate root source gate.
Adapted BODY sees C1/C2; this deliberately is not fully honest OOF.
"""
import hashlib,json,pathlib
import numpy as np
import torch
from actual_loader import HERE,ROOT,STORE,DATA,SERVICE,load_bound_stage,read,sha,ih,p1_module,BoundStage
from implicit_transfer import solve_lad,streamed_head_adjoint_vjp,numerical_geometry

ARMS=('frozen_body','stopped_head_body','full_implicit_body')
CHUNK=16
PROTOCOL_PATH=ROOT/'model_dream/MODEL_D1_ACTUAL_FIXED_PROTOCOL.json'

def protocol():
    binding=read(HERE/'D1_PROTOCOL_BINDING.json')
    path=pathlib.Path(binding['path'])
    if sha(path)!=binding['sha256']:raise ValueError('proposer fixed protocol changed')
    p=read(path)
    mechanism=p['fixed_mechanism']
    if mechanism['head_dimension']!=96 or mechanism['head_lambda_l2']!=.002 or mechanism['proposal_smooth_epsilon']!=.01:raise ValueError('fixed P1 head comparison')
    return p,binding['sha256']

def clone(theta):return {n:t.detach().clone().requires_grad_(True) for n,t in theta.items()}
def state_hash(theta):
    h=hashlib.sha256()
    for n,t in sorted(theta.items()):
        v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(list(v.shape)).encode());h.update(v.numpy().tobytes())
    return h.hexdigest()

def partition_C(C,fit_rows,X,names,fold,stage):
    lookup={r:i for i,r in enumerate(fit_rows)};column=names.index('spout_no');groups={}
    for row in C:
        category=json.dumps(float(X[lookup[row],column]),allow_nan=False,separators=(',',':'))
        groups.setdefault(category,[]).append(row)
    out=[[],[]];counts=[]
    for ordinal,category in enumerate(sorted(groups)):
        rows=sorted(groups[category],key=lambda row:(hashlib.sha256(f'MODEL_D1_C_PARTITION_V1|{fold}|{stage}|{int(row)}'.encode()).hexdigest(),row))
        start=ordinal%2;local=[[],[]]
        for j,row in enumerate(rows):local[(j+start)%2].append(row)
        out[0]+=local[0];out[1]+=local[1];counts.append(dict(category=category,C1=len(local[0]),C2=len(local[1])))
    if not out[0] or not out[1] or set(out[0])&set(out[1]) or set(out[0])|set(out[1])!=set(C):raise ValueError('nominal balanced C partition')
    return dict(C1=out[0],C2=out[1],C1_hash=ih(out[0]),C2_hash=ih(out[1]),category_counts=counts,identity='MODEL_D1_C_PARTITION_V1')

class Model:
    def __init__(self,stage,theta,beta,arm):
        self.stage=stage;self.theta=clone(theta);self.beta=beta.detach().clone();self.arm=arm
    def predict(self,X,parent=None):
        X=torch.as_tensor(X,dtype=torch.float64)
        if torch.any(self.beta):return self.stage.predict(self.theta,self.beta,X,CHUNK)
        # Genuine theta0/beta0 stage0 skips HEAD computations and normalization.
        time=[]
        with torch.no_grad():
            for start in range(0,len(X),CHUNK):time.append(self.stage.view.anchor_only(self.theta,X[start:start+CHUNK]))
        iron,_=self.stage.reference.predict(X.numpy())
        out=np.c_[iron,torch.cat(time).cpu().numpy()]
        if not np.isfinite(out).all() or (out<=0).any():raise FloatingPointError('zero final physical mean')
        return out
    def save(self,path):
        target=pathlib.Path(path).resolve();artifact=(ROOT/'artifacts').resolve()
        if ROOT.resolve() not in artifact.parents or not (STORE.resolve() in target.parents or artifact in target.parents):raise ValueError('D1 output outside explicit newroot store/artifacts')
        payload=[dict(config=w.config,names=w.names,binding=w.binding,checkpoints=w.checkpoints,sources=w.sources,coefficients=w.coefficients,rms=w.rms,beta=w.beta,mean_time=w.mean_time) for w in self.stage.worlds]
        torch.save(dict(format='D1_complete57_BODY_implicit96_v1',names=self.stage.names,binding=self.stage.binding,reference_binding=self.stage.reference_binding,
                        original_worlds=payload,theta={n:t.detach().cpu() for n,t in self.theta.items()},beta=self.beta.cpu(),normalization=self.stage.view.normalization,arm=self.arm),target)
    @classmethod
    def load(cls,path):
        d=torch.load(path,map_location='cpu',weights_only=False)
        if d['format']!='D1_complete57_BODY_implicit96_v1':raise ValueError('D1 graph format')
        old=p1_module();worlds=[old.pt.ParentTangentModel(**p) for p in d['original_worlds']]
        stage=BoundStage(d['names'],d['binding'],worlds,d['reference_binding'],old.Baseline(d['reference_binding'],d['names']))
        stage.view.normalization=d['normalization'];stage.teacher_hash_backstop()
        return cls(stage,d['theta'],d['beta'],d['arm'])

def exact_cross_numeric(theta,split):
    """Exact same cross LAD risk, detached geometry in bounded chunks."""
    geometries=[numerical_geometry(theta,split['view'],h['X'],CHUNK) for h in split['halves']]
    risk=0.;certs=[];betas=[];minimum=float('inf');scale=split['scale']
    for k in range(2):
        a,D=geometries[k];b,E=geometries[1-k]
        beta,cert=solve_lad((D/scale).numpy(),((split['halves'][k]['time']-a)/scale).numpy(),lambda_l2=.002)
        beta=torch.tensor(beta,dtype=torch.float64);fit=a+D@beta;pred=b+E@beta
        if not torch.isfinite(fit).all() or not torch.isfinite(pred).all() or min(float(fit.min()),float(pred.min()))<=0:raise FloatingPointError('exact finalmean positivity')
        minimum=min(minimum,float(fit.min()),float(pred.min()))
        risk+=.5*float(((pred-split['halves'][1-k]['time']).abs()/scale).mean())
        certs.append(cert);betas.append(beta)
    return dict(exact_cross_risk=risk,certificates=certs,betas=betas,finalmean_minimum=minimum,heads_re_solved=True,numerical_chunk=CHUNK)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('selection XOR refit')
    arm=config['arm']
    if arm not in ARMS:raise ValueError('fixed D1 arm')
    p,phash=protocol();x=np.asarray(x,float);y=np.asarray(y,float);query_x=np.asarray(query_x,float)
    stage=load_bound_stage(config,x,query_x,names);binding=stage.binding
    theta0=stage.theta0;theta=clone(theta0);beta0=torch.zeros(96,dtype=torch.float64)
    zero=Model(stage,theta0,beta0,arm)
    partition=partition_C(binding['correction_calibration_idx'],config['fit_idx'],x,names,binding['fold'],binding['stage'])
    if selected_settings is not None:
        if selected_settings['arm']!=arm or selected_settings['protocol_hash']!=phash:raise ValueError('fixed refit settings')
        for key,value in [('lambda_l2',.002),('epsilon',.01),('rank',96),('direction_seed',261003),('splitidentity','MODEL_D1_C_PARTITION_V1')]:
            if selected_settings[key]!=value:raise ValueError('fixed refit setting '+key)
        count=selected_settings['selectedaccepted_steps'];kind=selected_settings['selectedcandidate_kind']
        if type(count) is not int or not 0<=count<=4 or kind not in ('zero','head_only','body') or (kind!='body' and count!=0) or (kind=='body' and (count==0 or arm=='frozen_body')):raise ValueError('fixed selected checkpoint budget')
        if selected_settings['selectedcandidate_kind']=='zero':
            pred=zero.predict(query_x);stage.teacher_hash_backstop()
            return dict(model=zero,prediction=pred,train_prediction=zero.predict(x),selected_settings=selected_settings,
                        curves=[dict(refit_zero_skip_BODY_HEAD=True,partition=partition)],diagnostics=dict(actual_teacher_members=57,adapted_BODY_C_not_honest_OOF=True,outer_labels_used=False))
    lookup={r:i for i,r in enumerate(config['fit_idx'])}
    Crows=binding['correction_calibration_idx'];Cloc=[lookup[r] for r in Crows];Aloc=[lookup[r] for r in binding['teacher_fit_idx']]
    X=torch.tensor(x,dtype=torch.float64);C_X=X[Cloc];A_X=X[Aloc];truth=torch.tensor(y[Cloc,1],dtype=torch.float64)
    if not torch.isfinite(truth).all() or (truth<=0).any():raise ValueError('C targets')
    mean=float(truth.mean());stage.fix_initial_geometry(C_X,mean,CHUNK)
    halves=[]
    for key in ('C1','C2'):
        loc=[lookup[r] for r in partition[key]];halves.append(dict(X=X[loc],time=torch.tensor(y[loc,1],dtype=torch.float64)))
    split=dict(view=lambda t,z:stage.view.physical_anchor_and_head_design(t,z,stage.view.normalization),scale=mean,halves=halves)
    whole_cache={}
    geometry_hash=hashlib.sha256(stage.view.normalization['rms'].numpy().tobytes()+str(mean).encode()+ih(Crows).encode()+phash.encode()).hexdigest()
    def whole(t):
        key=state_hash(t)+'|'+geometry_hash
        if key not in whole_cache:
            a,D=numerical_geometry(t,split['view'],C_X,CHUNK)
            b,cert=solve_lad((D/mean).numpy(),((truth-a)/mean).numpy(),lambda_l2=.002)
            beta=torch.tensor(b,dtype=torch.float64);pred=a+D@beta
            if not torch.isfinite(pred).all() or (pred<=0).any():raise FloatingPointError('whole C final physical mean')
            whole_cache[key]=dict(beta=beta,certificate=cert,theta_state_hash=state_hash(t))
        return whole_cache[key]
    def numeric_time(t,b,z):
        a,D=numerical_geometry(t,split['view'],z,CHUNK);out=a+D@b
        if not torch.isfinite(out).all() or (out<=0).any():raise FloatingPointError('A/C final physical mean')
        return out
    first=whole(theta)
    initial_A=numeric_time(theta,first['beta'],A_X)
    candidates=[dict(kind='zero',steps=0,model=zero),dict(kind='head_only',steps=0,model=Model(stage,theta,first['beta'],arm))]
    curves=[dict(kind='head_only',partition=partition,certificate=first['certificate'],normalization_hash=geometry_hash,theta_state_hash=state_hash(theta),A_finalmean_minimum=float(initial_A.min()))]
    cap=4 if selected_settings is None else int(selected_settings['selectedaccepted_steps'])
    if selected_settings is not None and selected_settings['selectedcandidate_kind']=='head_only':cap=0
    accepted=0;opportunities=0
    if arm!='frozen_body' and cap:
        exact_before=exact_cross_numeric(theta,split)
        initial_norm=torch.sqrt(sum(v.square().sum() for v in theta0.values()))
        for opportunity in range(cap):
            if callback:callback()
            opportunities+=1
            grad=streamed_head_adjoint_vjp(theta,split,geometry_vjp=stage.view.geometry_vjp,chunk=CHUNK)
            for cert in grad['certificates']:
                numbers=[cert[k] for k in ('stationarity_linf','min_hessian_eigenvalue','objective','adjoint_residual_linf')]
                if not all(np.isfinite(numbers)) or not cert['converged'] or cert['stationarity_linf']>1e-10 or cert['adjoint_residual_linf']>1e-10 or cert['min_hessian_eigenvalue']<.002*.999999:raise FloatingPointError('uncertified smooth head/adjoint')
            chosen=grad['gradient'] if arm=='full_implicit_body' else grad['stopped_gradient']
            norm=torch.sqrt(sum(v.square().sum() for v in chosen.values()))
            if not torch.isfinite(norm) or any(not torch.isfinite(v).all() for v in chosen.values()):raise FloatingPointError('nonfinite BODY/adjoint gradient')
            if float(norm)<=1e-12:
                curves.append(dict(opportunity=opportunity+1,stationary=True,gradient_norm=float(norm)));break
            direction={n:-g/norm for n,g in chosen.items()};responses=[]
            with torch.no_grad():
                for start in range(0,len(A_X),CHUNK):
                    z=A_X[start:start+CHUNK];a=stage.view.anchor_only(theta,z)
                    responses.append(stage.view.anchor_directional_response(theta,z,direction)/a)
            rms=torch.cat(responses).square().mean().sqrt();paramcap=.001*float(initial_norm)
            radius=paramcap if float(rms)<=1e-12 else min(paramcap,.0025/float(rms))
            trial={n:(v+radius*direction[n]).detach().clone().requires_grad_(True) for n,v in theta.items()}
            exact_after=exact_cross_numeric(trial,split);nextwhole=whole(trial)
            current_A=numeric_time(theta,whole(theta)['beta'],A_X);trial_A=numeric_time(trial,nextwhole['beta'],A_X)
            relative=(trial_A-current_A)/current_A;trust_rms=float(relative.square().mean().sqrt());trust_max=float(relative.abs().max())
            accept=exact_after['exact_cross_risk']<exact_before['exact_cross_risk']-1e-8 and trust_rms<=.005 and trust_max<=.02
            curves.append(dict(opportunity=opportunity+1,gradient_norm=float(norm),radius=radius,linear_anchor_relative_rms=float(rms),accepted=accept,
                exact_risk_before=exact_before['exact_cross_risk'],exact_risk_after=exact_after['exact_cross_risk'],exact_certificates=exact_after['certificates'],
                smooth_adjoint_certificates=grad['certificates'],serving_trust_rms=trust_rms,serving_trust_max=trust_max,
                trial_theta_hash=state_hash(trial),current_theta_hash=state_hash(theta),candidate_per_opportunity=1))
            if not accept:break
            theta=trial;exact_before=exact_after;accepted+=1
            candidates.append(dict(kind='body',steps=accepted,model=Model(stage,theta,nextwhole['beta'],arm)))
    if selection_y is not None:
        labels=np.asarray(selection_y,float)[:,1];best=float('inf');selected=candidates[0]
        for candidate in candidates:
            pred=candidate['model'].predict(query_x);mae=float(abs(pred[:,1]-labels).mean())
            curves.append(dict(selection_candidate=candidate['kind'],accepted_steps=candidate['steps'],innerB_Time_MAE=mae))
            if mae<best-1e-8:best=mae;selected=candidate
        settings=dict(arm=arm,selectedcandidate_kind=selected['kind'],selectedaccepted_steps=selected['steps'],protocol_hash=phash,splitidentity='MODEL_D1_C_PARTITION_V1',
                      lambda_l2=.002,epsilon=.01,rank=96,direction_seed=261003)
        model=selected['model']
    else:
        model=Model(stage,theta,whole(theta)['beta'],arm);settings=selected_settings
    stage.teacher_hash_backstop()
    return dict(model=model,prediction=model.predict(query_x),train_prediction=model.predict(x),selected_settings=settings,curves=curves,
        diagnostics=dict(actual_teacher_members=57,A_only_starting_teacher=True,adapted_BODY_C_not_honest_OOF=True,outer_labels_used=False,
            offered_opportunity_cap=4,actual_proposed_opportunities=opportunities,actual_accepted_steps=accepted,frozen_noop_opportunities=4 if arm=='frozen_body' else 0,
            whole_head_unique_fits=len(whole_cache),requested_refit_steps=cap if selected_settings is not None else None,actual_refit_steps=accepted if selected_settings is not None else None,
            protocol_hash=phash,gradient_geometry_cache=False,whole_head_cache_includes_full_theta=True))
