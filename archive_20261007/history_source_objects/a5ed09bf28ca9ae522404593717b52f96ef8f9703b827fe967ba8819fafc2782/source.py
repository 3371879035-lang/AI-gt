"""Bounded support label-feature cross-moment graph; SOURCE ONLY.

Owned adaptation, not a reproduction of second-order GNN pooling.
Import requires caller preimport RAM admission and native thread=1.
No training adapter or fit authorization is supplied here.

Caller supplies fit-local encoded X and normalized fit Time labels. No IO, model
loading, labels from queries, preprocessing, or selection exists in this graph.
The actual worker is deliberately a separate gate, not authorized by this file.
"""
import torch
from torch import nn


class CrossMomentNet(nn.Module):
    def __init__(self, input_dim, width=48, neighbors=32, cross_moment_active=False):
        super().__init__()
        self.neighbors = int(neighbors)
        self.cross_moment_active = bool(cross_moment_active)
        self.cross_gate = nn.Parameter(torch.zeros(width))
        self.encoder = nn.Sequential(nn.Linear(input_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.key = nn.Linear(width, width, bias=False)
        self.label = nn.Linear(1, width)
        self.transfer = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.decoder = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, query_x, fit_x, fit_label, exclude=None, return_trace=False):
        if query_x.ndim != 2 or fit_x.ndim != 2 or query_x.shape[1] != fit_x.shape[1]:
            raise ValueError('Expected query/fit encoded matrices with common fields')
        if fit_label.shape != (len(fit_x), 1) or len(fit_x) < 2:
            raise ValueError('Expected current-fit Time label column with at least two supports')
        if not torch.isfinite(query_x).all() or not torch.isfinite(fit_x).all() or not torch.isfinite(fit_label).all():
            raise ValueError('Nonfinite fit/query values')
        mask = torch.zeros((len(query_x), len(fit_x)), dtype=torch.bool, device=query_x.device)
        if exclude is not None:
            if exclude.shape != mask.shape or exclude.dtype != torch.bool:
                raise ValueError('Exclusion must be an explicit query-by-fit boolean identity mask')
            mask = exclude
        available = (~mask).sum(1)
        if len(query_x) == 0 or (available < 1).any():
            raise ValueError('No available nonself support')
        zq = self.encoder(query_x)
        zm = self.encoder(fit_x)
        kq = self.key(zq)
        km = self.key(zm)
        distance = (kq[:, None] - km[None]).square().sum(-1) / kq.shape[1]
        distance = distance.masked_fill(mask, float('inf'))
        count = min(self.neighbors, int(available.min()))
        if count < 1:
            raise ValueError('Nonpositive context size')
        # Discrete neighborhood identity is not differentiated. Selected distances
        # and both query/support keys retain gradients, as in author's graph.
        indices = distance.detach().topk(count, largest=False, dim=1).indices
        selected_distance = distance.gather(1, indices)
        weights = torch.softmax(-selected_distance, dim=1)
        label_values = self.label(fit_label[indices])
        transfer_values = self.transfer(kq[:, None] - km[indices])
        values = label_values + transfer_values
        w = weights[:, :, None]
        u = torch.tanh(label_values)
        v = torch.tanh(transfer_values)
        uc = u - (w * u).sum(1, keepdim=True)
        vc = v - (w * v).sum(1, keepdim=True)
        cross = (w * uc * vc).sum(1)
        # Both arms own the same zero-initialized gate; control has no gate gradient.
        gate = torch.tanh(self.cross_gate) * float(self.cross_moment_active)
        latent = zq + (w * values).sum(1) + gate * cross
        prediction = self.decoder(latent)
        if return_trace:
            return prediction, dict(indices=indices, weights=weights, values=values,
                                    cross_moment=cross, gate=gate, latent=latent)
        return prediction, dict(indices=indices, weights=weights, values=values)
        return prediction

