"""D1 graph-native physical anchor and mutable-BODY HEAD response.

No checkpoint/data loader, cache, teacher fitting or external service. Sources
and checkpoints are explicit supplied objects, never paths opened here.
"""
import hashlib,json,types
import torch
from torch.func import functional_call,jvp

RANK=32
DIRECTION_SEED=261003

def direction(member,name,tensor,ordinal):
    # Exact P1 SHA-sign direction definition; values are fixed, theta-independent.
    import numpy as np
    key=json.dumps([DIRECTION_SEED,ordinal,int(member),name,list(tensor.shape)],separators=(',',':')).encode()
    signs=np.empty(tensor.numel(),dtype=np.float32)
    for start in range(0,len(signs),256):
        bits=np.unpackbits(np.frombuffer(hashlib.sha256(key+b'|'+str(start//256).encode()).digest(),dtype=np.uint8),bitorder='big')
        stop=min(len(signs),start+256);signs[start:stop]=(2*bits[:stop-start].astype(np.float32)-1)/(RANK**.5)
    return torch.from_numpy(signs.reshape(tensor.shape)).to(dtype=tensor.dtype,device=tensor.device)

def median_time(output):
    if output.ndim==3:output=output[:,:,1]
    if output.ndim!=2 or output.shape[1]!=1:raise ValueError('Time-only median output')
    return output[:,0]

class DifferentiableWorldView:
    def __init__(self,experts,coefficients,fixed_time,input_transforms=None,provenance=None):
        if len(experts)!=3 or any(len(w)!=19 for w in experts):raise ValueError('three complete19 worlds')
        self.experts=experts;self.coefficients=torch.as_tensor(coefficients)
        if self.coefficients.shape!=(3,19):raise ValueError('coefficients')
        self.fixed_time=fixed_time;self.input_transforms=input_transforms
        self.provenance=provenance or {};self.frozen=[];self.buffers=[];self.body_keys=[];self.initial_theta={}
        for branch,world in enumerate(experts):
            pf=[];bf=[]
            for ordinal,expert in enumerate(world):
                expert.eval()
                parameters={n:p.detach().clone() for n,p in expert.named_parameters()}
                pf.append(parameters);bf.append({n:b.detach().clone() for n,b in expert.named_buffers()})
                body=[n for n in parameters if n.startswith('backbone.')]
                head=[n for n in parameters if n.startswith('median_head.')]
                if not body or not head:raise ValueError('BODY/median HEAD whitelist')
                for n in body:
                    key=f'{branch}/{ordinal}/{n}';self.body_keys.append(key)
                    self.initial_theta[key]=parameters[n].detach().clone().requires_grad_(True)
            self.frozen.append(pf);self.buffers.append(bf)
        self.normalization=None

    def clone_initial_theta(self):
        return {n:v.detach().clone().requires_grad_(True) for n,v in self.initial_theta.items()}

    def member_geometry(self,theta,x,branch,ordinal):
        expert=self.experts[branch][ordinal]
        p={**self.frozen[branch][ordinal],**{n:theta[f'{branch}/{ordinal}/{n}'] for n in self.frozen[branch][ordinal] if n.startswith('backbone.')}}
        buffers=self.buffers[branch][ordinal]
        head={n:v for n,v in p.items() if n.startswith('median_head.')}
        inputs=x if self.input_transforms is None else self.input_transforms[branch][ordinal](x)
        def physical(h):
            return median_time(functional_call(expert,({**p,**h},buffers),(inputs,),strict=True))
        value=physical(head)
        tangents=[]
        for d in range(RANK):
            _,derivative=jvp(physical,(head,),({n:direction(ordinal,n,v,d) for n,v in head.items()},))
            tangents.append(derivative)
        return value.to(torch.float64),torch.stack(tangents,dim=1).to(torch.float64)

    def components(self,theta,x):
        if set(theta)!=set(self.body_keys):raise ValueError('mutable BODY whitelist')
        anchors=[];responses=[]
        fixed=self.fixed_time(x)
        if fixed.shape!=(len(x),3):raise ValueError('fixed A-only baseline shape')
        for branch,world in enumerate(self.experts):
            # P1 accumulates original physical float outputs in float64.
            # Casting preserves the BODY graph and allows a certified double
            # precision convex HEAD solve even for original float32 experts.
            anchor=fixed[:,branch].to(torch.float64)
            raw=torch.zeros((len(x),RANK),dtype=torch.float64,device=x.device)
            for ordinal,expert in enumerate(world):
                value,tangent=self.member_geometry(theta,x,branch,ordinal)
                coefficient=self.coefficients[branch,ordinal].to(dtype=torch.float64,device=x.device)
                anchor=anchor+coefficient*value.to(torch.float64)
                raw=raw+coefficient*tangent
            anchors.append(anchor);responses.append(raw)
        return torch.stack(anchors,1),torch.stack(responses,1)

    def physical_anchor_and_head_design(self,theta,fit_X,normalization):
        anchors,raw=self.components(theta,fit_X)
        # RMS and target mean are fixed at initial theta; no moving normalizer.
        rms=normalization['rms'];mean=normalization['mean_time']
        if rms.shape!=(3,32) or rms.requires_grad or (rms<=0).any():raise ValueError('frozen initial RMS')
        design=(mean*raw/rms/3).reshape(len(fit_X),96)
        return anchors.mean(1),design

    def geometry_vjp(self,theta,x,anchor_weights,design_weights):
        """Exact chain-rule VJP, one member graph at a time, then released.

        Weights include the implicit mixed term supplied by streamed adjoint.
        No stopped-head approximation is hidden in this geometry operation.
        """
        if self.normalization is None:raise ValueError('fixed normalization missing')
        output={n:torch.zeros_like(v) for n,v in theta.items()}
        norm=self.normalization;weights=design_weights.reshape(len(x),3,32)
        for branch in range(3):
            for ordinal in range(19):
                value,raw=self.member_geometry(theta,x,branch,ordinal)
                coefficient=self.coefficients[branch,ordinal].to(torch.float64)
                scalar=(anchor_weights*coefficient*value/3).sum()+(
                    weights[:,branch]*norm['mean_time']*coefficient*raw/norm['rms'][branch]/3).sum()
                keys=[f'{branch}/{ordinal}/{n}' for n in self.frozen[branch][ordinal] if n.startswith('backbone.')]
                gradients=torch.autograd.grad(scalar,[theta[n] for n in keys],allow_unused=True)
                for n,g in zip(keys,gradients):
                    if g is not None:output[n]=output[n]+g
                # No retained graph survives to the next member.
        return output

    def anchor_only(self,theta,x):
        fixed=self.fixed_time(x).to(torch.float64)
        branches=[]
        for branch in range(3):
            anchor=fixed[:,branch]
            for ordinal,expert in enumerate(self.experts[branch]):
                p={**self.frozen[branch][ordinal],**{n:theta[f'{branch}/{ordinal}/{n}'] for n in self.frozen[branch][ordinal] if n.startswith('backbone.')}}
                inputs=x if self.input_transforms is None else self.input_transforms[branch][ordinal](x)
                value=median_time(functional_call(expert,(p,self.buffers[branch][ordinal]),(inputs,),strict=True))
                anchor=anchor+self.coefficients[branch,ordinal].to(torch.float64)*value.to(torch.float64)
            branches.append(anchor)
        return torch.stack(branches,1).mean(1)

    def anchor_directional_response(self,theta,x,body_direction):
        output=torch.zeros(len(x),dtype=torch.float64,device=x.device)
        for branch in range(3):
            for ordinal,expert in enumerate(self.experts[branch]):
                frozen=self.frozen[branch][ordinal]
                body={n:theta[f'{branch}/{ordinal}/{n}'] for n in frozen if n.startswith('backbone.')}
                tangent={n:body_direction[f'{branch}/{ordinal}/{n}'] for n in body}
                inputs=x if self.input_transforms is None else self.input_transforms[branch][ordinal](x)
                def physical(b):return median_time(functional_call(expert,({**frozen,**b},self.buffers[branch][ordinal]),(inputs,),strict=True))
                _,derivative=jvp(physical,(body,),(tangent,))
                output=output+self.coefficients[branch,ordinal].to(torch.float64)*derivative.to(torch.float64)/3
        return output

    def functional_predict(self,theta,beta,X):
        if self.normalization is None:raise ValueError('normalization not fixed')
        anchor,design=self.physical_anchor_and_head_design(theta,X,self.normalization)
        return anchor+design@beta

    def fix_normalization(self,theta0,C_X,mean_time):
        if self.normalization is not None:raise ValueError('normalization already frozen')
        _,raw=self.components(theta0,C_X)
        # This is an initialization boundary, not a derivative path.
        rms=raw.square().mean(0).sqrt().detach().clone()
        rms=torch.where(rms>1e-12,rms,torch.ones_like(rms))
        self.normalization=dict(rms=rms,mean_time=float(mean_time))
        return self.normalization

def build_view_from_bound_checkpoints(names,binding,checkpoints,sources):
    """Explicit-object future adapter, not exercised by this synthetic gate.

    binding supplies 3*19 artifact hashes, A-only fixed_time torch callable and
    pure input transforms. No baseline lookup or hidden cache is permitted.
    """
    if len(checkpoints)!=3 or len(sources)!=3:raise ValueError('complete worlds')
    experts=[]
    for branch in range(3):
        models=[]
        for ordinal,(ck,src) in enumerate(zip(checkpoints[branch],sources[branch])):
            e=binding['entries'][branch][ordinal]
            if hashlib.sha256(src.encode()).hexdigest()!=e['serialized_source_sha256'] or ck['seed']!=e['actual_seed']:raise ValueError('source/seed binding')
            scope=types.ModuleType('_D1_explicit_source');exec(compile(src,'<D1-bound-source>','exec'),scope.__dict__)
            p=scope.validate_recipe(ck['recipe']);model=scope._model(len(p['input_features']),torch.ones((2,2)).numpy(),[1],p,ck['seed'])
            model.load_state_dict(ck['state_dict']);models.append(model)
        experts.append(models)
    return DifferentiableWorldView(experts,binding['coefficients'],binding['fixed_time'],binding['input_transforms'],binding)
