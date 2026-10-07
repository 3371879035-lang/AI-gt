"""Cold source-guided ModernNCA and established MiniEnsemble deepening.

These are existing mechanisms. This implementation is not an exact benchmark
reproduction. NCA uses one whole-FIT encoder pass per update in BOTH arms so
BatchNorm sees identical feature populations; SNS changes candidate-label
exposure, not the normalization population. All aliases of a query ID are
excluded. Label values are literal positive official FIT physical values.
"""
from __future__ import annotations
import math
import torch
from torch import nn

CONFIG = {'batch_size': 128, 'learning_rate': .001, 'weight_decay': .0001,
          'gradient_clip': 5., 'optimizer': 'AdamW', 'foreach': False, 'fused': False,
          'encoder_dtype': 'torch.float32', 'label_reduction_dtype': 'torch.float64',
          'inference_chunk': 64, 'nca_dim': 128, 'nca_block': 256,
          'nca_blocks': 2, 'plr_frequencies': 16, 'plr_embedding': 8,
          'plr_frequency_std': .1, 'nca_dropout': .1, 'temperature': 1.,
          'sns_fraction': .5, 'normalization_population': 'whole_FIT_once_per_update',
          'sns_candidates': 'uniform_without_replacement_union_minibatch',
          'risk': 'mean_target_FIT_unit_physical_MAE',
          'mini_members': 16, 'mini_width': 128, 'mini_blocks': 2,
          'mini_bins': 16, 'mini_embedding': 8, 'mini_dropout': .1,
          'mini_loss': 'mean_individual_member_MAE', 'mini_log_clip': [-6., 6.],
          'initialization': 'cold_no_legacy_model'}

class PLRLite(nn.Module):
    def __init__(self):
        super().__init__()
        self.frequencies = nn.Parameter(torch.randn(21,16)*.1)
        self.shared_linear = nn.Linear(32,8)
    def forward(self, x):
        phases = 2*math.pi*x[:,:21,None]*self.frequencies[None]
        e = torch.relu(self.shared_linear(torch.cat([phases.cos(),phases.sin()],-1)))
        cat = nn.functional.one_hot(x[:,21].long(),2).to(x.dtype)
        return torch.cat([e.flatten(1),cat],-1)

class NCABlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.BatchNorm1d(128),nn.Linear(128,256),
                                    nn.ReLU(),nn.Dropout(.1),nn.Linear(256,128))
    def forward(self, x): return self.layers(x)

class NCAMetric(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = PLRLite()
        self.encoder = nn.Linear(21*8+2,128)
        self.blocks = nn.Sequential(NCABlock(),NCABlock(),nn.BatchNorm1d(128))
    def encode(self, x): return self.blocks(self.encoder(self.embeddings(x)))

def literal_neighbors(query_keys, support_keys, support_y, allowed):
    if query_keys.ndim != 2 or support_keys.ndim != 2 or support_y.shape != (len(support_keys),2):
        raise ValueError('Literal neighbor shapes')
    if allowed.shape != (len(query_keys),len(support_keys)) or allowed.dtype != torch.bool or not bool(allowed.any(1).all()):
        raise ValueError('Every query needs legal support')
    # Direct coordinate differences avoid query-batch dependent GEMM/cdist path selection.
    distances = torch.cdist(query_keys,support_keys,p=2,compute_mode='donot_use_mm_for_euclid_dist')
    logits = -distances.to(torch.float64)
    logits = logits.masked_fill(~allowed,-torch.inf)
    weights = logits.softmax(1)
    prediction = weights@support_y.to(torch.float64)
    if not bool(torch.isfinite(weights).all()) or not bool(torch.isfinite(prediction).all()):
        raise ValueError('Nonfinite neighbor prediction')
    return prediction, weights

class PLE(nn.Module):
    def __init__(self, knots):
        super().__init__()
        self.register_buffer('knots',knots.float())
        widths = knots[:,1:]-knots[:,:-1]
        self.register_buffer('widths',widths.clamp_min(1e-6).float())
        self.weight = nn.Parameter(torch.randn(21,16,8)/math.sqrt(16))
        self.bias = nn.Parameter(torch.zeros(21,8))
    def forward(self,x):
        ramps = ((x[:,:21,None]-self.knots[None,:,:-1])/self.widths[None]).clamp(0,1)
        e = torch.einsum('bfi,fid->bfd',ramps,self.weight)+self.bias[None]
        return torch.cat([e.flatten(1),nn.functional.one_hot(x[:,21].long(),2).to(x.dtype)],-1)

class MiniHead(nn.Module):
    def __init__(self, knots, log_base):
        super().__init__()
        self.embeddings = PLE(knots)
        signs = (torch.randint(0,2,(16,22))*2-1).float()
        self.adapters = nn.Parameter(torch.cat([signs[:,:21].repeat_interleave(8,1),
                                                signs[:,21:].repeat_interleave(2,1)],1))
        self.body = nn.Sequential(nn.Linear(170,128),nn.ReLU(),nn.Dropout(.1),
                                  nn.Linear(128,128),nn.ReLU(),nn.Dropout(.1))
        self.head_weight = nn.Parameter(torch.randn(16,128)*.01)
        self.head_bias = nn.Parameter(torch.zeros(16))
        self.register_buffer('log_base',torch.as_tensor(log_base,dtype=torch.float32))
    def forward(self,x):
        h = self.embeddings(x)[:,None]*self.adapters[None]
        h = self.body(h)
        z = (h*self.head_weight[None]).sum(-1)+self.head_bias[None]+self.log_base
        return z.clamp(-6,6).double().exp()

class MiniEnsemble(nn.Module):
    def __init__(self, fit_x, fit_y, units):
        super().__init__()
        knots = torch.quantile(fit_x[:,:21].double(),torch.linspace(0,1,17,dtype=torch.float64,device=fit_x.device),dim=0).T
        base = torch.quantile((fit_y/units).log(), .5, dim=0, interpolation='lower')
        self.heads = nn.ModuleList([MiniHead(knots,base[t]) for t in range(2)])
    def member_predictions(self,x,units):
        return torch.stack([head(x) for head in self.heads],-1)*units[None,None]
