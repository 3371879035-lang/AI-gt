"""Training-only physical Time companion on pooled context; source-only, owned DSN-inspired adaptation.

Caller supplies fit-local encoded X and normalized fit Time labels. No IO, model
loading, labels from queries, preprocessing, or selection exists in this graph.
The actual worker is deliberately a separate gate, not authorized by this file.
"""
import torch
from torch import nn


class PhysicalCompanionNet(nn.Module):
    def __init__(self, input_dim, width=48, neighbors=32, auxiliary_shared_gradient=False):
        super().__init__()
        self.neighbors = int(neighbors)
        self.auxiliary_shared_gradient = bool(auxiliary_shared_gradient)
        self.encoder = nn.Sequential(nn.Linear(input_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.key = nn.Linear(width, width, bias=False)
        self.label = nn.Linear(1, width)
        self.transfer = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.decoder = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
        # Constructed after all original primary modules; original shared RNG initialization retained.
        self.companion = nn.Linear(width, 1)

    def forward(self, query_x, fit_x, fit_label, exclude=None, return_trace=False, return_aux=False):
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
        # and both query/support keys retain gradients in this owned adaptation.
        indices = distance.detach().topk(count, largest=False, dim=1).indices
        selected_distance = distance.gather(1, indices)
        weights = torch.softmax(-selected_distance, dim=1)
        values = self.label(fit_label[indices]) + self.transfer(kq[:, None] - km[indices])
        latent = zq + (weights[:, :, None] * values).sum(1)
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
