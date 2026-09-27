"""Train-only masked reconstruction, followed by independent target learning.

Evaluation inputs are inference-only. Epoch selection is internal and the
encoder is reconstructed from scratch on each stage's training rows.
"""
import hashlib
import numpy as np

DEFAULTS = dict(family='masked_features', pretrain=True, target_scope='time',
    width=32, epochs=200, min_epochs=30, patience=30, eval_every=5,
    pretrain_epochs=60, batch_size=256, mask_fraction=.3,
    learning_rate=.001, weight_decay=.003,linear_skip=True,shuffle_pretrain=False)


def validate_recipe(recipe):
    if set(recipe)-set(DEFAULTS):
        raise ValueError('Unknown recipe fields')
    p={**DEFAULTS, **recipe}
    if type(p['linear_skip']) is not bool or type(p['shuffle_pretrain']) is not bool:
        raise ValueError('Boolean child mechanism flags required')
    if p['shuffle_pretrain'] and not p['pretrain']: raise ValueError('Shuffle control needs pretraining')
    if p['family'] != DEFAULTS['family'] or p['target_scope'] not in ('time','iron') or type(p['pretrain']) is not bool:
        raise ValueError('Invalid mechanism/target')
    for k in ('width','epochs','min_epochs','patience','eval_every','pretrain_epochs','batch_size'):
        if type(p[k]) is not int or p[k]<1: raise ValueError(k)
    if p['min_epochs']>p['epochs'] or not 0<p['mask_fraction']<1:
        raise ValueError('Invalid training budget')
    for k in ('learning_rate','weight_decay'):
        if not np.isfinite(p[k]) or p[k]<0: raise ValueError(k)
    if not 0<p['learning_rate']<=.03: raise ValueError('learning_rate')
    return p


def state_hash(model):
    h=hashlib.sha256()
    for name,v in model.state_dict().items():
        h.update(name.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def preprocess(x):
    center=x.mean(0);scale=np.maximum(x.std(0),1e-6)
    return center,scale


def shuffle_columns(x,seed):
    rng=np.random.default_rng(seed+1701)
    return np.column_stack([rng.permutation(x[:,j]) for j in range(x.shape[1])])


def pretrain_encoder(x, recipe, seed):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    p=validate_recipe(recipe); x=np.asarray(x,float)
    if x.ndim!=2 or not np.isfinite(x).all(): raise ValueError('Invalid training features')
    center,scale=preprocess(x)
    pre_x=shuffle_columns(x,seed) if p['shuffle_pretrain'] else x
    z=torch.tensor((pre_x-center)/scale,dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        encoder=nn.Sequential(nn.Linear(x.shape[1]*2,p['width']),nn.GELU(),
                              nn.Linear(p['width'],p['width']),nn.GELU())
        decoder=nn.Linear(p['width'],x.shape[1])
    generator=torch.Generator().manual_seed(seed+101)
    curve=[]
    if p['pretrain']:
        opt=torch.optim.AdamW(list(encoder.parameters())+list(decoder.parameters()),lr=p['learning_rate'],weight_decay=p['weight_decay'])
        for epoch in range(p['pretrain_epochs']):
            total=0.; count=0
            for ix in torch.randperm(len(z),generator=generator).split(p['batch_size']):
                mask=(torch.rand(z[ix].shape,generator=generator)<p['mask_fraction']).float()
                # At least one reconstructed entry in each minibatch.
                mask[0,0]=1
                pred=decoder(encoder(torch.cat([z[ix]*(1-mask),mask],1)))
                loss=(((pred-z[ix])**2)*mask).sum()/mask.sum()
                opt.zero_grad();loss.backward();opt.step()
                total+=float(loss.detach())*len(ix);count+=len(ix)
            curve.append(dict(epoch=epoch+1,masked_mse=total/count))
    return encoder,dict(encoder_sha256=state_hash(encoder),reconstruction_curve=curve,
                        center=center.tolist(),scale=scale.tolist(),rows=len(x),labels_used=False)


def _stage(x,y,p,seed,stop=None,fixed_epochs=None):
    import torch
    from torch import nn
    encoder,pre=pretrain_encoder(x,p,seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+907)
        head=nn.Linear(p['width'],1)
        nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
    class TargetNetwork(nn.Module):
        def __init__(self):
            super().__init__();self.encoder=encoder;self.head=head
            if p['linear_skip']:
                self.skip=nn.Linear(x.shape[1],1,bias=False)
                nn.init.zeros_(self.skip.weight)
        def forward(self,a):
            out=self.head(self.encoder(a))
            if p['linear_skip']: out=out+self.skip(a[:,:x.shape[1]])
            return out
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+909);model=TargetNetwork()
    c=np.asarray(pre['center']);s=np.asarray(pre['scale'])
    def tensor(a):
        z=torch.tensor((np.asarray(a)-c)/s,dtype=torch.float32)
        return torch.cat([z,torch.zeros_like(z)],1)
    column=1 if p['target_scope']=='time' else 0
    median=float(np.median(y[:,column]));denom=float(y[:,column].mean())
    tx=tensor(x);ty=torch.tensor(y[:,[column]],dtype=torch.float32)
    def infer(a):
        model.eval()
        with torch.no_grad():
            return (median*torch.exp(model(tensor(a)).clamp(-8,8))).numpy().reshape(-1).astype(float)
    def loss_on(a,b): return float(np.abs(infer(a)-b[:,column]).mean()/denom)
    opt=torch.optim.AdamW(model.parameters(),lr=p['learning_rate'],weight_decay=p['weight_decay'])
    generator=torch.Generator().manual_seed(seed+911)
    curve=[];best=float('inf');selected=0;stall=0
    for epoch in range(1,(fixed_epochs if fixed_epochs is not None else p['epochs'])+1):
        model.train()
        for ix in torch.randperm(len(x),generator=generator).split(p['batch_size']):
            pred=median*torch.exp(model(tx[ix]).clamp(-8,8))
            loss=(pred-ty[ix]).abs().mean()/denom
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        if epoch%p['eval_every']==0 or epoch==p['epochs'] or epoch==fixed_epochs:
            row=dict(epoch=epoch,training_wmape=loss_on(x,y))
            if stop is not None:
                row['inner_stop_wmape']=loss_on(*stop)
                if row['inner_stop_wmape']<best-1e-6:
                    best=row['inner_stop_wmape'];selected=epoch;stall=0
                else: stall+=p['eval_every']
            curve.append(row)
            if stop is not None and epoch>=p['min_epochs'] and stall>=p['patience']: break
    if fixed_epochs is not None: selected=fixed_epochs
    # Inner model is used only to select epochs; callers freshly refit.
    return infer,dict(selected_epochs=selected,curve=curve,pretraining=pre,
        fitted_state_sha256=state_hash(model),target_median=median,parameter_count=sum(v.numel() for v in model.parameters()))


def fit_predict(recipe,x,y,xe,seed=260927,feature_names=None):
    from threadpoolctl import threadpool_limits
    p=validate_recipe(recipe);x,y,xe=map(lambda a:np.asarray(a,float),(x,y,xe))
    if len(x)<30 or y.shape!=(len(x),2) or xe.ndim!=2 or xe.shape[1]!=x.shape[1] or not all(np.isfinite(a).all() for a in (x,y,xe)) or (y<=0).any():
        raise ValueError('Invalid input arrays')
    order=np.random.default_rng(seed).permutation(len(x));k=max(1,int(np.ceil(.2*len(x))))
    tr,va=order[k:],order[:k]
    with threadpool_limits(limits=1):
        _,inner=_stage(x[tr],y[tr],p,seed,stop=(x[va],y[va]))
        infer,meta=_stage(x,y,p,seed,fixed_epochs=inner['selected_epochs'])
        column=1 if p['target_scope']=='time' else 0
        pred=np.tile(np.median(y,axis=0),(len(xe),1));pred[:,column]=infer(xe)
        train=np.tile(np.median(y,axis=0),(len(x),1));train[:,column]=infer(x)
    meta.update(inner=inner,inner_train=tr.tolist(),inner_stop=va.tolist(),
        train_predictions=train,recipe=p,feature_names=feature_names,independent_origin=True,
        test_pretraining=False,outer_evaluation_used_for_fitting=False)
    return pred,meta
