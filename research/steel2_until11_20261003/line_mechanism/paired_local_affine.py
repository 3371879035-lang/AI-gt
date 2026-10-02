"""Independent target-specific radial local affine regression and difference loss.

The input metric, local slopes, spline background and prototypes are fitted
from scratch. Same-nominal, fit-only nearest-neighbor edges supervise actual
target DIFFERENCES, not invented chronology, pseudo-labels or query truth.
This is a deterministic supervised model; it is not named predictive coding.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from mechanism_core import MechanismModel, fit_mechanism

TIME_FIELDS = ('total_press_diff','upper_press_diff','lower_press_diff',
    'furnace_throat_temp','hot_air_temp','coal_rate','all_quality',
    'air_press_ratio','coke_rate')
DEFAULTS = dict(n_bins=6, prototypes=16, pair_weight=.25, target_schema='time_recipe',
    lr=.003, weight_decay=.002, batch_size=128, max_epochs=180, patience=25)


class LocalAffineNet(nn.Module):
    def __init__(self, din, config):
        super().__init__()
        self.c = config
        self.g = int(config['n_bins'])+1
        self.din = din
        self.k = int(config['prototypes'])
        linear = list(range(0,21*self.g,self.g))+list(range(21*self.g,din))
        self.register_buffer('linear_indices',torch.tensor(linear,dtype=torch.long))
        self.ld = len(linear)
        self.register_buffer('feature_mask',torch.tensor(config['encoded_target_mask'],dtype=torch.float32))
        self.register_buffer('linear_mask',self.feature_mask[:,linear].clone())
        self.centers = nn.Parameter(torch.zeros(2,self.k,self.ld))
        self.raw_metric = nn.Parameter(torch.zeros(2,self.ld))
        self.log_bandwidth = nn.Parameter(torch.zeros(2))
        self.global_w = nn.Parameter(torch.zeros(2,din))
        self.global_b = nn.Parameter(torch.zeros(2))
        self.local_slopes = nn.Parameter(torch.zeros(2,self.k,self.ld))
        self.local_offsets = nn.Parameter(torch.zeros(2,self.k))
        self.partners = None
        self.graph_diagnostics = dict(graph_only_created_on_fit=True)

    def initialize_fit(self,tx,normalized,nominal,rng):
        q = tx[:,self.linear_indices].numpy()
        masks = self.linear_mask.numpy()
        y = normalized.numpy()
        partner = np.zeros((len(q),2),dtype=np.int64)
        distances = []
        with torch.no_grad():
            # Initial prediction is lawful current-fit ridge, trained from
            # supplied labels. Its solve is repeated independently in refit.
            for t in range(2):
                use = np.flatnonzero(self.feature_mask[t].numpy())
                design = np.c_[np.ones(len(tx)),tx.numpy()[:,use]]
                matrix = design.T@design
                matrix += np.diag(np.r_[.001,np.full(len(use),.1)])
                coeff = np.linalg.solve(matrix,design.T@y[:,t])
                self.global_b[t] = float(coeff[0])
                self.global_w[t,use] = torch.from_numpy(coeff[1:].astype('float32'))
                # Deterministic fit-data farthest-point seeds give local
                # support coverage without importing centers or weights.
                qt = q*masks[t]
                chosen = [int(rng.integers(len(q)))]
                minimum = np.square(qt-qt[chosen[0]]).sum(1)
                for _ in range(1,self.k):
                    j = int(np.argmax(minimum))
                    chosen.append(j)
                    minimum = np.minimum(minimum,np.square(qt-qt[j]).sum(1))
                self.centers[t].copy_(torch.from_numpy(q[chosen]))
                # Nominal categories are never continuous sample order.
                for value in np.unique(nominal):
                    rows = np.flatnonzero(nominal==value)
                    if len(rows)<2:
                        partner[rows,t] = rows
                        continue
                    sub = qt[rows]
                    for start in range(0,len(rows),128):
                        dd = np.square(sub[start:start+128,None]-sub[None]).sum(2)
                        local = np.arange(start,min(start+128,len(rows)))
                        dd[np.arange(len(local)),local] = np.inf
                        pick = dd.argmin(1)
                        partner[rows[local],t] = rows[pick]
                        distances.extend(dd[np.arange(len(local)),pick].tolist())
        self.partners = torch.from_numpy(partner)
        self.graph_diagnostics = dict(fit_graph_rows=len(tx),
            same_nominal_neighbors=True, self_edge_count=int((partner==np.arange(len(q))[:,None]).sum()),
            neighbor_mean_squared_distance=float(np.mean(distances)) if distances else 0.,
            fit_only_real_target_differences=True, query_graph_created=False)

    def components(self,x):
        q = x[:,self.linear_indices]
        diff = (q[:,None,None,:]-self.centers[None])*self.linear_mask[None,:,None,:]
        metric = (.05+F.softplus(self.raw_metric))*self.linear_mask
        distance = (diff.square()*metric[None,:,None,:]).sum(-1)/\
            self.linear_mask.sum(1).clamp_min(1)[None,:,None]
        bandwidth = self.log_bandwidth.exp().clamp(.2,4.)
        gates = (-distance/bandwidth[None,:,None].square()).softmax(-1)
        local = self.local_offsets[None]+(diff*self.local_slopes[None]).sum(-1)/\
            self.linear_mask.sum(1).sqrt().clamp_min(1)[None,:,None]
        base = x@(self.global_w*self.feature_mask).T+self.global_b
        return base+(gates*local).sum(-1),dict(gates=gates,diff=diff,distance=distance,local=local)

    def forward(self,x):
        return self.components(x)

    def fit_loss(self,model,tx,ty,normalized,denominators,ix):
        if self.partners is None:
            raise ValueError('Fit-only graph must be initialized before supervision')
        pred,_ = self(tx[ix])
        physical = model.physical_tensor(pred)
        risk = ((physical-ty[ix]).abs()/denominators).mean()
        paired = physical.new_zeros(())
        if float(self.c['pair_weight']) != 0:
            partners = self.partners[ix]
            neighbor,_ = self(tx[partners.reshape(-1)])
            physical_neighbor = model.physical_tensor(neighbor).reshape(len(ix),2,2)
            diagonal = physical_neighbor[:,torch.arange(2),torch.arange(2)]
            truth_neighbor = ty[partners,torch.arange(2)]
            delta_prediction = physical-diagonal
            delta_truth = ty[ix]-truth_neighbor
            # Edges with no other same-category fit neighbor contribute zero.
            paired = ((delta_prediction-delta_truth).abs()/denominators).mean()
        loss = risk+float(self.c['pair_weight'])*paired
        return loss,dict(physical_WMAPE=float(risk.detach()),
            fit_neighbor_difference_WMAPE=float(paired.detach()), training_objective=float(loss.detach()))

    def diagnostics(self,x):
        self.eval()
        with torch.no_grad():
            p,trace = self(x)
            gate = trace['gates']
            local_effect = (gate*trace['local']).sum(-1)
            return dict(local_effect_mean_abs=float(local_effect.abs().mean()),
                mean_gate_entropy=float(-(gate*gate.clamp_min(1e-12).log()).sum(-1).mean()),
                local_slope_norm=float(self.local_slopes.norm()),
                metric_weight_range=[float((.05+F.softplus(self.raw_metric)).min()),
                                     float((.05+F.softplus(self.raw_metric)).max())],
                active_target_specific_features=self.feature_mask.sum(1).tolist(),
                paired_supervision_active=bool(self.c['pair_weight']),
                same_function_for_fit_and_query=True, **self.graph_diagnostics)


class PairedLocalAffineModel(MechanismModel):
    network_class = LocalAffineNet


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    c = {**DEFAULTS,**config}
    if selected_settings is not None:
        for key in DEFAULTS:
            if key in selected_settings:
                c[key] = selected_settings[key]
    fields = [name for name in names if name!='spout_no']
    if c['target_schema'] not in ('time_recipe','all_fields'):
        raise ValueError('Unknown target-specific recipe')
    g = int(c['n_bins'])+1
    # Nominal one-hot width is current-fit, never copied out of selection.
    from model_common import Preprocessor
    prep = Preprocessor(x,names,c['n_bins'])
    mask = np.ones((2,prep.output_dim),dtype=float)
    if c['target_schema']=='time_recipe':
        for i,name in enumerate(fields):
            if name not in TIME_FIELDS:
                mask[1,i*g:(i+1)*g] = 0.
    c['encoded_target_mask'] = mask.tolist()
    value = fit_mechanism(PairedLocalAffineModel,DEFAULTS,c,x,y,parent,query_x,
        query_parent,names,seed,selection_y,selected_settings,callback)
    return value
