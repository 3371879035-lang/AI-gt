"""Parameter-neighborhood minimax learning for within-row field Attention.
Exact same Adam control has radius0; frozen failed CDF source is untouched.
"""
import copy
import numpy as np
import torch
from torch import nn
from model_common import Preprocessor, TabularModel, threads
from sharpness import sharpness_step

DEFAULTS = dict(optimizer='sam', sharp_radius=0.05, backbone='field_attention', objective='point', target_mode='direct',
    width=32, layers=2, heads=2, n_bins=4, target_bins=32, dropout=0.05,
    lr=0.001, weight_decay=0.001, batch_size=128, max_epochs=180, patience=25)


def histogram_crps(probabilities, edges, truth):
    """Exact CRPS for a finite-support piecewise-uniform distribution.

    probabilities: [N, targets, bins]; edges: [targets, bins+1].
    Outside-support distance is included and has no model gradient. All fit
    targets lie in this support; training never receives outer targets.
    """
    width = edges[:, 1:] - edges[:, :-1]
    fraction = ((truth[:, :, None] - edges[None, :, :-1]) / width).clamp(0, 1)
    prefix = probabilities.cumsum(-1) - probabilities
    a, p, v = prefix, probabilities, fraction
    lower = a.square()*v + a*p*v.square() + p.square()*v.pow(3)/3
    upper = (a-1).square()*(1-v) + (a-1)*p*(1-v.square()) + p.square()*(1-v.pow(3))/3
    tails=(edges[:,0]-truth).clamp_min(0)+(truth-edges[:,-1]).clamp_min(0)
    return (width*(lower+upper)).sum(-1)+tails


def histogram_median(probabilities, edges):
    cumulative = probabilities.cumsum(-1)
    index = (cumulative < 0.5).sum(-1).clamp(max=probabilities.shape[-1]-1)
    prefix = cumulative-probabilities
    previous = prefix.gather(-1, index[..., None]).squeeze(-1)
    mass = probabilities.gather(-1, index[..., None]).squeeze(-1).clamp_min(1e-8)
    left = edges[:, :-1].expand(len(probabilities), -1, -1).gather(-1, index[..., None]).squeeze(-1)
    width = (edges[:, 1:]-edges[:, :-1]).expand(len(probabilities), -1, -1).gather(-1, index[..., None]).squeeze(-1)
    return left+width*((0.5-previous)/mass).clamp(0, 1)


class FieldBlock(nn.Module):
    def __init__(self, c):
        super().__init__(); w=c['width']
        self.norm1=nn.LayerNorm(w); self.norm2=nn.LayerNorm(w)
        self.attention=nn.MultiheadAttention(w,c['heads'],dropout=c['dropout'],batch_first=True)
        self.ff=nn.Sequential(nn.Linear(w,2*w),nn.GELU(),nn.Dropout(c['dropout']),nn.Linear(2*w,w))
    def forward(self, t):
        q=self.norm1(t); t=t+self.attention(q,q,q,need_weights=False)[0]
        return t+self.ff(self.norm2(t))


class DistributionNet(nn.Module):
    def __init__(self, d_input, c):
        super().__init__(); self.config=c; w=c['width']; g=c['n_bins']+1
        self.group_width=g
        if c['backbone']=='field_attention':
            self.field_maps=nn.ModuleList([nn.Linear(g,w) for _ in range(21)])
            self.category_map=nn.Linear(d_input-21*g,w)
            self.field_id=nn.Parameter(torch.randn(1,22,w)*0.02)
            self.cls=nn.Parameter(torch.randn(1,1,w)*0.02)
            self.blocks=nn.ModuleList([FieldBlock(c) for _ in range(c['layers'])])
            self.norm=nn.LayerNorm(w)
        elif c['backbone']=='mlp':
            self.body=nn.Sequential(nn.Linear(d_input,w),nn.GELU(),nn.Linear(w,w),nn.GELU())
        else: raise ValueError('Unknown backbone')
        self.head=nn.Linear(w,2*c['target_bins'] if c['objective']=='cdf' else 2)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        if c['objective']=='cdf':
            self.register_buffer('edges',torch.tensor(c['cdf_edges'],dtype=torch.float32))
            with torch.no_grad(): self.head.bias.copy_(torch.tensor(c['cdf_log_prior'],dtype=torch.float32).flatten())
    def representation(self, x):
        if self.config['backbone']=='mlp': return self.body(x)
        g=self.group_width
        t=torch.stack([m(x[:,i*g:(i+1)*g]) for i,m in enumerate(self.field_maps)]+[self.category_map(x[:,21*g:])],1)
        t=t+self.field_id; t=torch.cat([self.cls.expand(len(x),-1,-1),t],1)
        for block in self.blocks: t=block(t)
        return self.norm(t[:,0])
    def forward(self, x, steps=None, training_graph=False):
        raw=self.head(self.representation(x))
        if self.config['objective']=='cdf':
            probabilities=raw.reshape(len(x),2,self.config['target_bins']).softmax(-1)
            p=histogram_median(probabilities,self.edges)
            return p[:,None,:],dict(probabilities=probabilities)
        return raw[:,None,:],{}


class DistributionModel(TabularModel):
    network_class=DistributionNet


def fit_support(target, bins):
    edges=np.quantile(target,np.linspace(0,1,bins+1),axis=0).T
    # Degenerate quantiles receive an explicitly recorded positive width.
    for j in range(2):
        for k in range(1,bins+1): edges[j,k]=max(edges[j,k],edges[j,k-1]+1e-5)
    counts=np.stack([np.histogram(target[:,j],edges[j])[0]+1 for j in range(2)])
    prior=counts/counts.sum(1,keepdims=True)
    return edges.tolist(),np.log(prior).tolist()


def fit_predict(config, x, y, parent, query_x, query_parent, names, seed,
                selection_y=None, selected_settings=None, callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):
        raise ValueError('Use inner selection labels OR fixed refit settings, never both')
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<3 or y.shape!=(len(x),2) or not np.isfinite(y).all(): raise ValueError('Bad fit targets')
    c={**DEFAULTS,**config}
    if c['objective']!='point' or c['optimizer'] not in ('sam','adam'): raise ValueError('This reset tests point loss and SAM vs Adam only')
    if selected_settings is not None:
        for k in DEFAULTS:
            if k in selected_settings: c[k]=selected_settings[k]
        epochs=int(selected_settings['epochs'])
    else: epochs=int(c['max_epochs'])
    if not 1<=epochs<=350: raise ValueError('Invalid epoch budget')
    residual=c['target_mode']=='parent_residual'
    if residual and np.asarray(parent).shape!=y.shape: raise ValueError('Fit OOF parent missing')
    target=y-parent if residual else y
    torch.manual_seed(int(seed));rng=np.random.default_rng(seed)
    prep=Preprocessor(x,names,c['n_bins']);yc=np.median(target,0);ys=np.maximum(target.std(0),1e-3)
    normalized=(target-yc)/ys
    if c['objective']=='cdf':
        # Rebuilt for EVERY fit, not copied from selection or the full dataset.
        c['cdf_edges'],c['cdf_log_prior']=fit_support(normalized,c['target_bins'])
    elif c['objective']!='point': raise ValueError('Unknown objective')
    tx=torch.from_numpy(prep.transform(x));ty=torch.from_numpy(normalized.astype('float32'))
    weight=ys/np.maximum(np.abs(y).mean(0),1e-6);weight/=weight.mean();tw=torch.from_numpy(weight.astype('float32'))
    net=DistributionNet(prep.output_dim,c);model=DistributionModel(net,c,prep,yc,ys)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    best=float('inf');best_epoch=0;state=None;stale=0;curves=[]
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all(): raise ValueError('Bad inner labels')
    for epoch in range(1,epochs+1):
        if callback: callback()
        net.train();order=rng.permutation(len(x));losses=[];sharp_losses=[]
        for start in range(0,len(x),c['batch_size']):
            ix=order[start:start+c['batch_size']];opt.zero_grad()
            def closure():
                p,trace=net(tx[ix],training_graph=True)
                return ((p[:,0]-ty[ix]).abs()*tw).mean()
            step=sharpness_step(net.parameters(),opt,closure,c['sharp_radius'] if c['optimizer']=='sam' else 0.)
            losses.append(step['base_loss']);sharp_losses.append(step['sharp_loss'])
        if selection_y is not None:
            prediction=model.predict(query_x,query_parent)
            validation=float((np.abs(prediction-selection_y).sum(0)/np.abs(selection_y).sum(0)).mean())
            curves.append(dict(epoch=epoch,training_objective=float(np.mean(losses)),training_perturbed_objective=float(np.mean(sharp_losses)),selection_wmape=validation))
            if validation<best-1e-7:
                best=validation;best_epoch=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else: stale+=1
            if stale>=c['patience']: break
        else: curves.append(dict(epoch=epoch,training_objective=float(np.mean(losses)),training_perturbed_objective=float(np.mean(sharp_losses))))
    if state is not None: net.load_state_dict(state)
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs}
    settings.update(target_order=['Iron','Time'],parent_used=residual,fit_local_preprocessing=True,
        support_and_prior_rebuilt_on_current_fit=True,architecture_inspired_not_exact_paper_reproduction=True,
        output_statistic='conditional histogram median' if c['objective']=='cdf' else 'point L1 prediction')
    return dict(prediction=model.predict(query_x,query_parent),train_prediction=model.predict_train(x,parent),
        model=model,selected_settings=settings,curves=curves)
