"""ModernNCA-inspired fit-only neighborhood learning, with OOF-residual variant.

Memory is exactly the stage's supplied fit rows. Training masks the query's own
label before softmax. No query labels or other query rows enter the predictor.
"""
import torch
from torch import nn
from model_common import TabularModel,fit_network


class RetrievalNet(nn.Module):
    def __init__(self,din,config):
        super().__init__(); self.config=config; w=int(config['width'])
        self.fixed=bool(config.get('fixed_metric',False))
        if not self.fixed:
            self.metric=nn.Sequential(nn.Linear(din,w),nn.ReLU(),nn.Linear(w,w))
            self.diagonal=nn.Parameter(torch.zeros(din))
            self.log_temperature=nn.Parameter(torch.zeros(2))

    def representation(self,x):
        if self.fixed: return x
        # Direct coordinates preserve field information; a learned nonlinear
        # component changes geometry instead of compressing all signal to a token.
        return torch.cat((x*torch.exp(self.diagonal.clamp(-3,3)),self.metric(x)),dim=1)

    def forward(self,q,memory,memory_y,exclude=None):
        q=self.representation(q); keys=self.representation(memory)
        dist=torch.cdist(q,keys,p=2).square()/q.shape[1]
        mask=None
        if exclude is not None:
            if exclude.ndim==1:
                mask=torch.arange(len(keys))[None,:]==exclude[:,None]
            else: mask=exclude
            if mask.all(1).any(): raise ValueError('No non-self fit context')
        if not torch.isfinite(dist).all(): raise FloatingPointError('Nonfinite learned distances')
        temperatures=torch.full((2,),float(self.config['temperature'])) if self.fixed else torch.exp(self.log_temperature.clamp(-6,3))*float(self.config['temperature'])
        heads=[]; entropies=[]
        for column in range(2):
            logits=-dist/temperatures[column]
            # Mask AFTER temperature division: inf/learned_temperature otherwise
            # creates 0*inf NaNs in its gradient, despite finite softmax outputs.
            if mask is not None: logits=logits.masked_fill(mask,float('-inf'))
            weights=torch.softmax(logits,dim=1)
            heads.append(weights@memory_y[:,column]); entropies.append(-(weights*weights.clamp_min(1e-12).log()).sum(1))
        return torch.stack(heads,dim=1),dict(neighbor_entropy=torch.stack(entropies,dim=1).detach().mean(0).tolist())


class RetrievalModel(TabularModel):
    network_class=RetrievalNet


DEFAULTS=dict(width=64,n_bins=8,fixed_metric=False,temperature=.12,memory_fraction=.65,
              target_mode='direct',lr=.001,weight_decay=.0003,batch_size=128,max_epochs=250,patience=30)


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,**kwargs):
    return fit_network(RetrievalModel,DEFAULTS,config,x,y,parent,query_x,query_parent,names,seed,**kwargs)
