"""Attention-conditioned strictly convex hierarchical joint predictive coding.

Original mechanism, not a reproduction of a paper. Joint states (h1,h2,t)
minimize input-error and two learned hierarchy-error energies exactly. Training
and serving call the identical differentiable SPD solve; no K or test labels.
Labels clamp t only in the current-fit auxiliary phase. No parent predictions.
"""
import math
import numpy as np
import torch
from torch import nn
from mechanism_core import MechanismModel, fit_mechanism

DEFAULTS = dict(n_bins=4, width=24, layers=2, latent1=12, latent2=8,
    use_joint=True, clamped_weight=.025, measurement_weight=.4,
    lr=.0015, weight_decay=.001, batch_size=128, max_epochs=130, patience=22)


class FieldBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.n1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width)
        self.proj = nn.Linear(width, width)
        self.n2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2*width), nn.GELU(), nn.Linear(2*width, width))

    def forward(self, x):
        b,n,d = x.shape
        q,k,v = self.qkv(self.n1(x)).reshape(b,n,3,2,d//2).permute(2,0,3,1,4)
        att = (q@k.transpose(-1,-2)/math.sqrt(d//2)).softmax(-1)
        x = x + self.proj((att@v).transpose(1,2).reshape(b,n,d))
        return x + self.ff(self.n2(x))


class EquilibriumNet(nn.Module):
    def __init__(self, din, config):
        super().__init__()
        self.c = config
        self.g = int(config['n_bins'])+1
        w = int(config['width'])
        if w % 2:
            raise ValueError('Attention width must have two heads')
        self.d1 = int(config['latent1'])
        self.d2 = int(config['latent2'])
        self.dim = self.d1+self.d2+2
        self.maps = nn.ModuleList([nn.Linear(self.g,w) for _ in range(21)])
        self.category = nn.Linear(din-21*self.g,w)
        self.ids = nn.Parameter(torch.randn(1,23,w)*.02)
        self.cls = nn.Parameter(torch.zeros(1,1,w))
        self.blocks = nn.ModuleList([FieldBlock(w) for _ in range(int(config['layers']))])
        self.anchor = nn.Linear(w,self.d1)
        self.precision = nn.Linear(w,21)
        self.P = nn.Parameter(torch.randn(self.d2,self.d1)/math.sqrt(self.d1))
        self.C = nn.Parameter(torch.randn(2,self.d2)*.12)
        self.measurement = nn.Parameter(torch.randn(21,self.dim)*.12)
        self.register_buffer('fit_initialization_marker', torch.zeros(1))

    def initialize_fit(self, tx, normalized, nominal, rng):
        # No labels enter the input encoder or solve. This hook owns no teacher.
        self.fit_initialization_marker.fill_(1.)

    def encode(self, x):
        t = torch.stack([layer(x[:,i*self.g:(i+1)*self.g])
            for i,layer in enumerate(self.maps)]+[self.category(x[:,21*self.g:])],1)
        t = torch.cat((self.cls.expand(len(x),-1,-1),t),1)+self.ids
        for block in self.blocks:
            t = block(t)
        h = t[:,0]
        a = 2.*torch.tanh(self.anchor(h)/2.)
        q = .1+.9*torch.sigmoid(self.precision(h))
        v = x[:,:21*self.g].reshape(len(x),21,self.g)[:,:,0]
        return a,q,v

    def system(self, a, q, v):
        # R is block-lower-triangular with positive diagonal. R'R is SPD,
        # independently of data, attention precision and learned couplings.
        eye1 = torch.eye(self.d1,device=a.device,dtype=a.dtype)
        eye2 = torch.eye(self.d2,device=a.device,dtype=a.dtype)
        eye_t = torch.eye(2,device=a.device,dtype=a.dtype)
        zero12 = a.new_zeros(self.d1,self.d2+2)
        r1 = torch.cat((math.sqrt(.5)*eye1,zero12),1)
        r2 = torch.cat((-self.P,eye2,a.new_zeros(self.d2,2)),1)
        r3 = math.sqrt(.5)*torch.cat((a.new_zeros(2,self.d1),-self.C,eye_t),1)
        R = torch.cat((r1,r2,r3),0)
        D = .5*torch.tanh(self.measurement)
        precision = q*float(self.c['measurement_weight'])
        H = R.T@R + torch.einsum('ni,bn,nj->bij',D,precision,D)
        b = torch.cat((.5*a,a.new_zeros(len(a),self.d2+2)),1) + (precision*v)@D
        return H,b,D,precision

    @staticmethod
    def solve_free(H,b):
        return torch.linalg.solve(H,b.unsqueeze(-1)).squeeze(-1)

    @staticmethod
    def solve_clamped(H,b,truth):
        n = H.shape[-1]-2
        latent = torch.linalg.solve(H[:,:n,:n],
            (b[:,:n]-(H[:,:n,n:]@truth.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1)).squeeze(-1)
        return torch.cat((latent,truth),1)

    def initial(self,a):
        h2 = a@self.P.T
        t = h2@self.C.T
        return torch.cat((a,h2,t),1)

    def energy(self,s,a,D,precision,v):
        h1,h2,t = s.split((self.d1,self.d2,2),1)
        return .25*(h1-a).square().sum(1)+.5*(h2-h1@self.P.T).square().sum(1)+\
            .25*(t-h2@self.C.T).square().sum(1)+.5*((s@D.T-v).square()*precision).sum(1)

    def forward(self,x,force_joint=None):
        a,q,v = self.encode(x)
        H,b,D,precision = self.system(a,q,v)
        use = self.c['use_joint'] if force_joint is None else bool(force_joint)
        s = self.solve_free(H,b) if use else self.initial(a)
        return s[:,-2:],dict(a=a,v=v,H=H,b=b,D=D,precision=precision,s=s)

    def fit_loss(self,model,tx,ty,normalized,denominators,ix):
        pred,trace = self(tx[ix])
        risk = ((model.physical_tensor(pred)-ty[ix]).abs()/denominators).mean()
        free = self.solve_free(trace['H'],trace['b'])
        clamped = self.solve_clamped(trace['H'],trace['b'],normalized[ix])
        ef = self.energy(free,trace['a'],trace['D'],trace['precision'],trace['v'])
        ec = self.energy(clamped,trace['a'],trace['D'],trace['precision'],trace['v'])
        contrast = (ec-ef).mean()
        loss = risk+float(self.c['clamped_weight'])*contrast
        return loss,dict(physical_WMAPE=float(risk.detach()),
            fit_label_clamped_energy_gap=float(contrast.detach()), training_objective=float(loss.detach()))

    def diagnostics(self,x):
        self.eval()
        with torch.no_grad():
            _,t = self(x,force_joint=True)
            initial = self.initial(t['a'])
            solved = t['s']
            residual = (t['H']@solved.unsqueeze(-1)).squeeze(-1)-t['b']
            e0 = self.energy(initial,t['a'],t['D'],t['precision'],t['v'])
            e1 = self.energy(solved,t['a'],t['D'],t['precision'],t['v'])
            h = t['H']
            # Explicit causal intervention: remove target-to-latent Hessian
            # couplings while retaining the SAME solved system's rhs/diagonals.
            cut = h.clone()
            cut[:,:-2,-2:] = 0.
            cut[:,-2:,:-2] = 0.
            separated = self.solve_free(cut,t['b'])
            return dict(exact_stationarity_max=float(residual.abs().max()),
                energy_before=float(e0.mean()),energy_after=float(e1.mean()),
                energy_increase_max=float((e1-e0).max()),
                target_movement_mean_abs=float((solved[:,-2:]-initial[:,-2:]).abs().mean()),
                target_latent_coupling_norm=float(h[:,:-2,-2:].square().sum((1,2)).sqrt().mean()),
                coupling_cut_prediction_change=float((separated[:,-2:]-solved[:,-2:]).abs().mean()),
                measurement_target_operator_norm=float(t['D'][:,-2:].norm()),
                minimum_eigenvalue=float(torch.linalg.eigvalsh(h).min()),
                exact_solve_deployed=bool(self.c['use_joint']),no_query_labels=True)


class AttentionEquilibriumModel(MechanismModel):
    network_class = EquilibriumNet


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    return fit_mechanism(AttentionEquilibriumModel,DEFAULTS,config,x,y,parent,
        query_x,query_parent,names,seed,selection_y,selected_settings,callback)
