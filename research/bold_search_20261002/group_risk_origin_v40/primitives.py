"""Detached real-group risk weighting; no query or dataset access."""
import hashlib
import numpy as np
import torch


class GroupRiskState:
    def __init__(self,groups,risk='adaptive',eta=1.0):
        if groups<1 or risk not in ('equal','adaptive'):raise ValueError('Finite real groups and valid risk')
        self.groups=int(groups);self.risk=risk;self.eta=float(eta)
        if self.eta!=1.0:raise ValueError('Fixed adversary step, no sweep')
        self.log_weights=torch.zeros(self.groups,dtype=torch.float64)
        self.updates=0

    def objective(self,losses,indices):
        if losses.ndim!=1 or indices.shape!=losses.shape or len(losses)==0:
            raise ValueError('Nonempty per-row losses and FIT group indices')
        if not torch.isfinite(losses).all() or (losses.detach()<0).any():
            raise ValueError('Finite nonnegative supervised losses')
        if indices.dtype!=torch.int64 or int(indices.min())<0 or int(indices.max())>=self.groups:
            raise ValueError('Valid group assignments')
        counts=torch.bincount(indices,minlength=self.groups)
        sums=torch.zeros(self.groups,dtype=losses.dtype).scatter_add(0,indices,losses)
        means=sums/torch.clamp(counts,min=1)
        present=counts>0
        with torch.no_grad():
            if self.risk=='adaptive':
                # Absent group log weights receive no fabricated loss increment.
                self.log_weights+=self.eta*means.detach()*present
                self.log_weights-=torch.logsumexp(self.log_weights,dim=0)
            probabilities=torch.softmax(self.log_weights,dim=0)
            # Normalize log weights on the observed simplex directly, so an
            # extremely downweighted sole-present group still has weight one.
            observed=torch.zeros_like(probabilities)
            observed[present]=torch.softmax(self.log_weights[present],dim=0)
        self.updates+=1
        objective=torch.sum(means*observed)
        return objective,dict(group_count=int(present.sum()),rows=len(losses),
            mean_group_loss=float(means[present].detach().mean()),
            max_group_loss=float(means[present].detach().max()),
            probability_entropy=float(-torch.special.xlogy(probabilities,probabilities).sum()),
            maximum_probability=float(probabilities.max()),
            probabilities_sha256=hashlib.sha256(probabilities.numpy().tobytes()).hexdigest(),
            absent_group_has_no_loss_update=True,adversary_detached=not observed.requires_grad)

    def probabilities(self):return torch.softmax(self.log_weights,dim=0)


def fit_groups(raw):
    raw=np.asarray(raw,float)
    if raw.ndim!=2 or raw.shape[1]!=25 or not np.isfinite(raw).all():
        raise ValueError('Bound raw22 official features plus actual parent')
    values,indices=np.unique(raw[:,21],return_inverse=True)
    if not set(values.tolist())<={1.,2.}:raise ValueError('Official spout1/2 only, not sample IDs or discretized labels')
    return values,torch.tensor(indices,dtype=torch.int64)
