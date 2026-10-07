"""Independent, from-scratch SCARF-inspired feature representation primitives.

Author Algorithm1 uses clean->corrupt N by N similarities, not 2N SimCLR.
Our frozen-encoder regression protocol and LayerNorm are explicit adaptations.
This module has no file/network/query-truth/teacher access.
"""
from __future__ import annotations
import hashlib
import math
import torch
from torch import nn
from torch.nn import functional as F

MODEL_CONFIG = {
    'official_fields': 22, 'continuous_fields': 21, 'category_values': [0, 1],
    'encoder_width': 128, 'representation_dim': 32, 'projection_dim': 64,
    'corruption_rate': .6, 'corrupted_fields_each_row': 13, 'temperature': 1.,
    'normalization': 'pointwise_LayerNorm', 'dropout': 0.,
    'encoder_dtype': 'float32', 'loss_reduction_dtype': 'float64',
    'head': 'linear_log_ratio_then_exp', 'log_clip': [-6., 6.],
    'pretrain_loss': 'one_way_NxN_cosine_CE_minus_logN',
    'category_corruption': 'whole_original_category_then_onehot',
    'donor_distribution': 'independent_per_field_current_FIT_empirical_marginal',
}


def tensor_hash(x):
    a = x.detach().cpu().contiguous().numpy()
    return hashlib.sha256(str(a.dtype).encode()+repr(a.shape).encode()+a.tobytes()).hexdigest()


def state_hash(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode()); h.update(tensor_hash(value).encode())
    return h.hexdigest()


def validate_fields(x):
    if x.ndim != 2 or x.shape[1] != 22 or not bool(torch.isfinite(x).all()):
        raise ValueError('Expected exactly 22 finite official FIT feature fields')
    if not bool(((x[:, 21] == 0) | (x[:, 21] == 1)).all()):
        raise ValueError('Packet category must be lawful canonical 0/1')


class FitPreprocessor(nn.Module):
    def __init__(self, fit_x):
        super().__init__(); validate_fields(fit_x)
        if len(fit_x) < 2: raise ValueError('At least two FIT rows')
        # Stats are defined in float64 from this FIT bank only.
        z = fit_x[:, :21].double()
        mean = z.mean(0); variance = (z-mean).square().mean(0)
        constant = variance == 0
        scale = torch.where(constant, torch.ones_like(variance), variance.sqrt())
        self.register_buffer('mean', mean)
        self.register_buffer('scale', scale)
        self.register_buffer('constant', constant)

    def forward(self, x):
        validate_fields(x)
        z = ((x[:, :21].double()-self.mean)/self.scale).float()
        category = F.one_hot(x[:, 21].long(), num_classes=2).float()
        return torch.cat((z, category), 1)


class FeatureRepresentation(nn.Module):
    def __init__(self, fit_x):
        super().__init__()
        self.preprocessor = FitPreprocessor(fit_x)
        self.encoder = nn.Sequential(
            nn.Linear(23,128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128,128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128,32), nn.LayerNorm(32))
        self.projection = nn.Sequential(nn.Linear(32,64), nn.ReLU(), nn.Linear(64,64))

    def encode(self, x):
        return self.encoder(self.preprocessor(x))

    def project(self, x):
        return self.projection(self.encode(x))


def corruption_plan(rows, fit_rows, generator):
    """CPU plans make donor and mask streams serializable across CPU/CUDA.

    Sampling a FIT donor separately for every row and original field realizes
    empirical marginal draws. Self donors are legal. Constants can be selected
    without changing their value. The category is ONE original field.
    """
    if rows < 2 or fit_rows < 2: raise ValueError('Contrastive rows/FIT size')
    selected = torch.rand((rows,22), generator=generator).argsort(1)[:, :13]
    mask = torch.zeros((rows,22), dtype=torch.bool).scatter_(1, selected, True)
    donor = torch.randint(fit_rows, (rows,22), generator=generator)
    return mask, donor


def apply_corruption(x, fit_x, mask, donor):
    validate_fields(x); validate_fields(fit_x)
    if mask.shape != x.shape or mask.dtype != torch.bool or donor.shape != x.shape or donor.dtype != torch.long:
        raise ValueError('Corruption plan shape/dtype')
    if not bool((mask.sum(1) == 13).all()) or not bool(((donor >= 0)&(donor < len(fit_x))).all()):
        raise ValueError('Corruption plan must stay in current FIT bank')
    mask = mask.to(x.device); donor = donor.to(x.device)
    fields = torch.arange(22, device=x.device)[None, :]
    corrupt = torch.where(mask, fit_x[donor, fields], x)
    validate_fields(corrupt)
    return corrupt


def scarf_loss(clean_projection, corrupt_projection):
    """Literal author Algorithm1: CE(diagonal) - log N, one-way N by N.

    The -logN constant comes from the author's (1/N)*sum exp denominator;
    it affects logged values but not gradients. It is deliberately retained.
    No target distances, support labels, query truth, or 2N self mask exist.
    """
    a, b = clean_projection, corrupt_projection
    if a.ndim != 2 or b.shape != a.shape or len(a) < 2:
        raise ValueError('Contrastive projection pair shape')
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError('Nonfinite contrastive projection')
    a = a.double(); b = b.double()
    norm_a = a.norm(dim=1,keepdim=True); norm_b = b.norm(dim=1,keepdim=True)
    if not bool((norm_a>0).all() and (norm_b>0).all()):
        raise ValueError('Zero projection is not a cosine representation')
    a = a/norm_a; b = b/norm_b
    logits = (a@b.T)/MODEL_CONFIG['temperature']
    return F.cross_entropy(logits, torch.arange(len(a),device=a.device))-math.log(len(a))


class PhysicalHead(nn.Module):
    def __init__(self, fit_y):
        super().__init__()
        if fit_y.ndim != 2 or fit_y.shape[1] != 2 or not bool(torch.isfinite(fit_y).all() and (fit_y>0).all()):
            raise ValueError('Only finite positive physical FIT labels for head')
        unit = fit_y.double().mean(0)
        base = torch.quantile((fit_y.double()/unit).log(), .5, dim=0, interpolation='lower')
        self.register_buffer('units', unit)
        self.register_buffer('log_base', base)
        self.linear = nn.Linear(32,2)
        nn.init.zeros_(self.linear.weight); nn.init.zeros_(self.linear.bias)

    def forward(self, features):
        log_ratio = self.linear(features).double()+self.log_base
        return log_ratio.clamp(-6.,6.).exp()*self.units


def physical_loss(prediction, fit_y, units):
    if prediction.shape != fit_y.shape or prediction.ndim != 2 or prediction.shape[1] != 2:
        raise ValueError('Physical MAE shape')
    if not bool(torch.isfinite(prediction).all() and torch.isfinite(fit_y).all() and (fit_y>0).all()):
        raise ValueError('Physical FIT risk finite/positive')
    return ((prediction.double()-fit_y.double()).abs()/units).mean()
