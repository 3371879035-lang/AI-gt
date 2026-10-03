"""FIT target-ranked geometry and a literal support-label value decoder.

New mathematics implementation from the RNC objective, not copied author code.
One distinct FIT view is an adaptation of the author's two-view recipe.
No label embedding, output MLP, reconstruction auxiliary, or query-only readout.
"""
import hashlib
import numpy as np
import torch
from torch import nn

TEMPERATURE=2.0
DTYPE=torch.float32

def rnc_loss(features,targets,T=TEMPERATURE):
    """Single-view RNC: -L2/T, target L1; self excluded, ties use >=.

    Sorting target distances allows a suffix logsumexp denominator. Every item
    in a tie group uses the suffix beginning at the group's FIRST position.
    Complexity O(n^2 log n); targets only define discrete ordering.
    """
    if float(T)!=TEMPERATURE:raise ValueError('Frozen RNC temperature')
    if features.ndim!=2 or targets.ndim!=2 or len(features)!=len(targets) or len(features)<2:
        raise ValueError('RNC geometry/target shape')
    if not torch.isfinite(features).all() or not torch.isfinite(targets).all():raise ValueError('Nonfinite RNC')
    n=len(features)
    similarity=-torch.linalg.vector_norm(features[:,None,:]-features[None,:,:],dim=-1)/T
    distances=(targets.detach()[:,None,:]-targets.detach()[None,:,:]).abs().sum(-1)
    offdiag=~torch.eye(n,dtype=torch.bool,device=features.device)
    similarity=similarity[offdiag].reshape(n,n-1)
    distances=distances[offdiag].reshape(n,n-1)
    sorted_distances,order=torch.sort(distances,dim=1,stable=True)
    logits=torch.gather(similarity,1,order)
    suffix=torch.logcumsumexp(logits.flip(1),dim=1).flip(1)
    index=torch.arange(n-1,device=features.device)[None,:].expand(n,-1)
    first=torch.ones_like(sorted_distances,dtype=torch.bool)
    first[:,1:]=sorted_distances[:,1:]!=sorted_distances[:,:-1]
    starts=torch.where(first,index,torch.zeros_like(index)).cummax(dim=1).values
    denominator=torch.gather(suffix,1,starts)
    result=(denominator-logits).mean()
    if not torch.isfinite(result):raise ValueError('Nonfinite RNC objective')
    return result

def kernel_weights(query_keys,support_keys,T=TEMPERATURE,mask=None):
    """Label-free feature geometry; masks are True only for lawful support IDs."""
    if float(T)!=TEMPERATURE:raise ValueError('Frozen kernel temperature')
    if query_keys.ndim!=2 or support_keys.ndim!=2 or query_keys.shape[1]!=support_keys.shape[1] or len(query_keys)==0 or len(support_keys)==0:
        raise ValueError('Kernel key shape')
    if not torch.isfinite(query_keys).all() or not torch.isfinite(support_keys).all():raise ValueError('Kernel nonfinite key')
    # Float64 probability arithmetic preserves small masses and improves grouping
    # stability. This is an explicit numerical adaptation, not a different metric.
    difference=query_keys.double()[:,None,:]-support_keys.double()[None,:,:]
    logits=-torch.linalg.vector_norm(difference,dim=-1)/T
    if mask is not None:
        if mask.shape!=logits.shape or mask.dtype!=torch.bool:raise ValueError('Allowed support mask')
        mask=mask.to(device=logits.device)
        if not mask.any(dim=1).all():raise ValueError('Empty lawful support row')
        logits=logits.masked_fill(~mask,-torch.inf)
    weights=logits.softmax(dim=1)
    if not torch.isfinite(weights).all():raise ValueError('Kernel probability failure')
    return weights

def literal_kernel(query_keys,support_keys,values,T=TEMPERATURE,mask=None):
    """Values enter output unchanged, through label-free nonnegative weights.

    No learned output multiplier, bias, label transform or normalization exists.
    Consequently d output / d support value = weight and a common value shift
    shifts every prediction equally (up to floating point precision).
    """
    if values.ndim!=2 or len(values)!=len(support_keys) or not torch.isfinite(values).all():
        raise ValueError('Literal label values')
    weights=kernel_weights(query_keys,support_keys,T,mask)
    # Explicit row-wise reduction avoids GEMM algorithm changes when queries are
    # grouped differently. Values remain untouched and weights remain label-free.
    prediction=(weights[:,:,None]*values.double()[None,:,:]).sum(dim=1)
    return prediction,weights

def kernel_diagnostics(weights,support_keys,mask=None):
    with torch.no_grad():
        diag=dict(context_entropy=float(-(weights*weights.clamp_min(1e-300).log()).sum(1).mean()),
            weight_mass_max_error=float((weights.sum(1)-1).abs().max()),
            effective_support=float(weights.square().sum(1).reciprocal().mean()),
            maximum_weight=float(weights.max()),minimum_positive_weight=float(weights[weights>0].min()),
            allowed_support_min=int(mask.sum(1).min()) if mask is not None else len(support_keys),
            key_RMS=float(support_keys.detach().double().square().mean().sqrt()),
            key_across_support_SD=float(support_keys.detach().double().std(dim=0,unbiased=False).mean()),
            support_labels_enter_output_as_literal_values=True,temperature=TEMPERATURE)
    return diag

def id_allowed_mask(query_ids,support_ids,excluded_support_ids=None,device=None):
    """Actual row IDs, including optional WHOLE FIT query chunk exclusion."""
    q=np.asarray(query_ids);s=np.asarray(support_ids)
    if q.ndim!=1 or s.ndim!=1 or len(s)==0 or len(np.unique(s))!=len(s):raise ValueError('Unique support IDs required')
    allowed=q[:,None]!=s[None,:]
    if excluded_support_ids is not None:
        ex=np.asarray(excluded_support_ids)
        if ex.ndim!=1:raise ValueError('Excluded actual IDs')
        allowed&=~np.isin(s,ex)[None,:]
    if not allowed.any(1).all():raise ValueError('Empty support after ID role exclusion')
    return torch.tensor(allowed,dtype=torch.bool,device=device)

class Preprocessor:
    """Official raw22 feature statistics learned only from actual FIT."""
    def fit(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=24 or not np.isfinite(a[:,:22]).all():raise ValueError('Official feature22 shape')
        self.center=a[:,:21].mean(0);self.scale=a[:,:21].std(0)
        self.scale=np.where(self.scale<1e-8,1.,self.scale)
        self.categories=sorted(np.unique(a[:,21]).tolist())
        return self
    def transform(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=24 or not np.isfinite(a[:,:22]).all():raise ValueError('Official feature22 query')
        z=(a[:,:21]-self.center)/self.scale
        cat=np.zeros((len(a),len(self.categories)+1),np.float32)
        for i,val in enumerate(a[:,21]):
            cat[i,self.categories.index(float(val)) if float(val) in self.categories else len(self.categories)]=1.
        return torch.tensor(z.reshape(len(a),7,3),dtype=DTYPE),torch.tensor(cat,dtype=DTYPE)
    def digest(self):
        h=hashlib.sha256()
        h.update(self.center.tobytes());h.update(self.scale.tobytes());h.update(np.asarray(self.categories,float).tobytes())
        return h.hexdigest()

class FeatureAttention(nn.Module):
    def __init__(self):
        super().__init__();self.dim=32;self.heads=4
        self.norm=nn.LayerNorm(32)
        self.q=nn.Linear(32,32);self.k=nn.Linear(32,32);self.v=nn.Linear(32,32);self.out=nn.Linear(32,32)
        self.ff_norm=nn.LayerNorm(32);self.ff=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
    def forward(self,x):
        normalized=self.norm(x)
        def split(t):return t.reshape(len(t),t.shape[1],4,8).transpose(1,2)
        q,k,v=split(self.q(normalized)),split(self.k(normalized)),split(self.v(normalized))
        probability=(q@k.transpose(-1,-2)/np.sqrt(8.)).softmax(-1)
        value=(probability@v).transpose(1,2).reshape(x.shape)
        x=x+self.out(value)
        return x+self.ff(self.ff_norm(x))

class Net(nn.Module):
    """Only active feature-only Transformer state; 64D unnormalized keys."""
    def __init__(self,categories,outputs=1):
        super().__init__();self.outputs=int(outputs)
        self.numeric=nn.Linear(3,32);self.category=nn.Linear(categories+1,32)
        self.field=nn.Parameter(torch.randn(22,32)*.02);self.CLS=nn.Parameter(torch.randn(2,32)*.02)
        self.row_blocks=nn.ModuleList([FeatureAttention() for _ in range(2)])
        self.row_norm=nn.LayerNorm(32)
    def groups(self,z):
        u=z.reshape(len(z),21);i=torch.arange(21,device=z.device)
        return torch.stack([u[:,(i+shift)%21] for shift in (0,1,3)],dim=-1)
    def encode(self,z,cat):
        feature=self.numeric(self.groups(z))+self.field[:21]
        token=torch.cat([feature,(self.category(cat)+self.field[21])[:,None,:]],1)
        state=torch.cat([self.CLS[None,:,:].expand(len(z),-1,-1),token],1)
        for block in self.row_blocks:state=block(state)
        return self.row_norm(state[:,:2,:]).reshape(len(z),64)
    def forward(self,qz,qcat,sz,scat,sy):
        if sy.shape[1]!=self.outputs:raise ValueError('Declared target dimensions')
        keys=self.encode(torch.cat([qz,sz]),torch.cat([qcat,scat]))
        prediction,weights=literal_kernel(keys[:len(qz)],keys[len(qz):],sy)
        return prediction,kernel_diagnostics(weights,keys[len(qz):])

def state_hash(state):
    h=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        h.update(name.encode());h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()
