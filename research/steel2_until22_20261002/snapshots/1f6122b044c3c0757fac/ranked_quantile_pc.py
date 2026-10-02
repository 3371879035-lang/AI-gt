"""Fit-ranked semi-permeable feature Attention with joint quantile PC.

Architecture ideas from the author's ExcelFormer source: gated tokens/feedforward,
small Attention initialization and triangular feature mixing. Custom fit-only MI
ordering, nominal category token, learned token pooling and ordered quantile/PC
readout. No augmentation, external weights, row chronology or full-paper claim.
"""
import copy
import numpy as np
import torch
from torch import nn
from model_common import Preprocessor,threads

DEFAULTS=dict(backbone='attention',objective='quantiles',origin='direct',steps=3,
    mask=True,ordering='mutual_information',init_scale=.1,
    n_bins=4,width=32,layers=2,heads=2,dropout=.05,lr=.001,weight_decay=.001,
    batch_size=128,max_epochs=180,patience=25)
TAU=np.arange(1,10,dtype=float)/10
GAP_FLOOR=1e-4
INC=np.zeros((9,8))
for i in range(9):
    if i<4:INC[i,i:4]=-1
    if i>4:INC[i,4:i]=1

def ordered_quantiles(raw):
    a=torch.as_tensor(INC,dtype=raw.dtype,device=raw.device)
    return raw[:,0,None]+(nn.functional.softplus(raw[:,1:])+GAP_FLOOR)@a.T

def pinball(quantiles,target,median_only=False):
    if median_only:return .5*(target-quantiles[:,4]).abs()
    tau=torch.as_tensor(TAU,dtype=target.dtype,device=target.device)
    error=target[:,None]-quantiles
    return torch.maximum(tau*error,(tau-1)*error).mean(1)

def initial_raw(target):
    q=np.quantile(np.asarray(target,float),TAU);g=np.maximum(np.diff(q)-GAP_FLOOR,1e-6)
    return np.r_[q[4],np.log(np.expm1(g))].tolist()

def fit_field_order(prep,x,target,ordering,seed):
    from sklearn.feature_selection import mutual_info_regression
    z=prep.transform(x);g=prep.n_bins+1
    numerical=z[:,:21*g].reshape(len(x),21,g)[:,:,0]
    category=z[:,21*g:].argmax(1)
    fields=np.c_[numerical,category]
    if ordering=='canonical':return list(range(22)),[0.]*22
    scores=mutual_info_regression(fields,np.asarray(target,float),
        discrete_features=np.r_[np.zeros(21,dtype=bool),True],n_neighbors=3,random_state=int(seed))
    if not np.isfinite(scores).all():raise FloatingPointError('Invalid fit-only field information')
    order=sorted(range(22),key=lambda i:(-float(scores[i]),i))
    return order,scores.tolist()


def attenuate(layer,scale):
    nn.init.kaiming_uniform_(layer.weight,a=np.sqrt(5))
    with torch.no_grad():layer.weight.mul_(scale)
    if layer.bias is not None:nn.init.zeros_(layer.bias)


class GatedToken(nn.Module):
    def __init__(self,d,w):
        super().__init__();self.value=nn.Linear(d,w);self.gate=nn.Linear(d,w)
    def forward(self,x):return self.value(x)*self.gate(x).tanh()


class Block(nn.Module):
    def __init__(self,c):
        super().__init__();w=c['width'];self.n1=nn.LayerNorm(w);self.n2=nn.LayerNorm(w)
        self.masked=c['mask'];self.heads=c['heads'];self.dropout=c['dropout']
        self.qkv=nn.Linear(w,3*w);self.out=nn.Linear(w,w);self.ff=nn.Linear(w,2*w)
        for layer in (self.qkv,self.out,self.ff):attenuate(layer,c['init_scale'])
    def forward(self,t):
        x=self.n1(t);b,n,w=x.shape
        q,k,v=self.qkv(x).chunk(3,-1)
        q,k,v=[a.reshape(b,n,self.heads,w//self.heads).transpose(1,2) for a in (q,k,v)]
        scores=q@k.transpose(-1,-2)/np.sqrt(w//self.heads)
        if self.masked:
            forbidden=torch.triu(torch.ones((n,n),dtype=torch.bool,device=x.device),diagonal=1)
            scores=scores.masked_fill(forbidden,float('-inf'))
        attention=nn.functional.softmax(scores,-1)
        attention=nn.functional.dropout(attention,p=self.dropout,training=self.training)
        mixed=(attention@v).transpose(1,2).reshape(b,n,w)
        t=t+nn.functional.dropout(self.out(mixed),p=self.dropout,training=self.training)
        value,gate=self.ff(self.n2(t)).chunk(2,-1)
        return t+nn.functional.dropout(value*gate.tanh(),p=self.dropout,training=self.training)


class QuantileNet(nn.Module):
    def __init__(self,d,c):
        super().__init__();self.c=c;g=c['n_bins']+1;w=c['width'];self.g=g
        self.maps=nn.ModuleList([GatedToken(g,w) for _ in range(21)])
        self.cat=GatedToken(d-21*g,w)
        self.register_buffer('field_order',torch.tensor(c['field_order'],dtype=torch.long))
        self.blocks=nn.ModuleList([Block(c) for _ in range(c['layers'])]);self.norm=nn.LayerNorm(w)
        self.pool=nn.Parameter(torch.full((22,),1/22))
        self.head=nn.Linear(w,9);self.decoder_hidden=nn.Linear(w,16);self.decoder_head=nn.Linear(16,9)
        for layer in (self.head,self.decoder_head):
            nn.init.zeros_(layer.weight)
            with torch.no_grad():layer.bias.copy_(torch.tensor(c['initial_raw'],dtype=torch.float32))
    def representation(self,x):
        tokens=torch.stack([m(x[:,i*self.g:(i+1)*self.g]) for i,m in enumerate(self.maps)]+[self.cat(x[:,21*self.g:])],1)
        tokens=tokens[:,self.field_order]
        for block in self.blocks:tokens=block(tokens)
        return self.norm(torch.einsum('bfw,f->bw',tokens,self.pool))
    def decode(self,z):return ordered_quantiles(self.decoder_head(self.decoder_hidden(z).tanh()))
    def decoder_jacobian(self,z):
        h=self.decoder_hidden(z).tanh();raw=self.decoder_head(h)
        jr=torch.einsum('kh,bh,hw->bkw',self.decoder_head.weight,1-h.square(),self.decoder_hidden.weight)
        a=torch.as_tensor(INC,dtype=z.dtype,device=z.device)
        jac=jr[:,0,None,:]+torch.einsum('qg,bg,bgw->bqw',a,raw[:,1:].sigmoid(),jr[:,1:,:])
        return ordered_quantiles(raw),jac
    def energy(self,z,q,anchor):
        return .5*(z-anchor).square().mean(1)+.5*(q-self.decode(z)).square().mean(1)
    def partial_gradients(self,z,q,anchor):
        decoded,jac=self.decoder_jacobian(z);err=q-decoded
        gz=(z-anchor)/z.shape[1]-torch.einsum('bqw,bq->bw',jac,err)/q.shape[1]
        gq=err/q.shape[1]
        return gz,gq
    def forward(self,x,steps=None):
        steps=self.c['steps'] if steps is None else int(steps)
        if steps not in (0,1,3):raise ValueError('Only frozen steps or diagnostics0/1/3')
        a=self.representation(x);z=a;q=ordered_quantiles(self.head(a));q0=q
        energies=[self.energy(z,q,a)];latent=[];target=[];fractions=[]
        for _ in range(steps):
            gz,gq=self.partial_gradients(z,q,a)
            rate=torch.full((len(x),1),.2,dtype=x.dtype,device=x.device)
            accepted=torch.zeros((len(x),1),dtype=torch.bool,device=x.device)
            nz,nq=z,q;used=torch.zeros_like(rate)
            for _ in range(16):
                # Precondition only dimension scaling. q is a convex blend of
                # two ordered vectors for every proposed .2-or-smaller rate.
                cz=z-rate*z.shape[1]*gz;cq=q-rate*q.shape[1]*gq
                ok=(self.energy(cz,cq,a)[:,None]<=energies[-1][:,None]+1e-8)&~accepted
                nz=torch.where(ok,cz,nz);nq=torch.where(ok,cq,nq);used=torch.where(ok,rate,used)
                accepted=accepted|ok;rate=torch.where(accepted,rate,rate*.5)
                if bool(accepted.all()):break
            latent.append((nz-z).abs().mean());target.append((nq-q).abs().mean());fractions.append(used.mean())
            z,q=nz,nq;energies.append(self.energy(z,q,a))
        return q,dict(initial=q0,energy=energies,latent_motion=latent,quantile_motion=target,accepted_rates=fractions)

class QuantilePCModel:
    def __init__(self,config,prep,center,scale,net):
        self.config=config;self.prep=prep;self.center=center;self.scale=scale;self.net=net
    def normalized(self,x,steps=None,diagnostics=False):
        self.net.eval();tx=torch.from_numpy(self.prep.transform(x));out=[];trace=[]
        with torch.no_grad():
            for start in range(0,len(tx),128):
                q,t=self.net(tx[start:start+128],steps=steps);out.append(q[:,4].numpy().astype(float))
                if diagnostics:
                    trace.append(dict(rows=len(q),energy=[float(e.mean()) for e in t['energy']],
                        latent_motion=[float(v) for v in t['latent_motion']],quantile_motion=[float(v) for v in t['quantile_motion']],
                        accepted_rates=[float(v) for v in t['accepted_rates']],minimum_quantile_gap=float(q.diff(dim=1).min())))
        return np.concatenate(out) if out else np.empty(0),trace
    def predict_with_steps(self,x,parent=None,steps=3,diagnostics=False):
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():
            raise ValueError('Matching finite Nx2 parent required')
        threads();t,trace=self.normalized(x,steps,diagnostics);out=np.asarray(parent,float).copy()
        out[:,1]=self.center+self.scale*t
        if self.config['origin']=='residual':out[:,1]+=parent[:,1]
        return out,trace
    def predict(self,x,parent=None):return self.predict_with_steps(x,parent,self.config['steps'])[0]
    def save(self,path):
        torch.save(dict(config=self.config,prep=self.prep.__dict__,center=self.center,scale=self.scale,state=self.net.state_dict()),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(v.pop('prep'))
        net=QuantileNet(prep.output_dim,v['config']);net.load_state_dict(v.pop('state'));return cls(prep=prep,net=net,**v)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection OR frozen refit')
    c={**DEFAULTS,**config}
    if c['mask'] not in (True,False) or c['ordering'] not in ('mutual_information','canonical') or c['init_scale']!=.1:raise ValueError('Unknown ordered-attention mechanism')
    if c['backbone'] not in ('attention',) or c['origin'] not in ('direct','residual') or c['objective'] not in ('quantiles','median') or c['steps'] not in (0,3):
        raise ValueError('Unknown ordered-response mechanism')
    if c['width']!=32 or c['layers']!=2 or c['heads']!=2 or c['n_bins']!=4:raise ValueError('No width/depth/bin grid')
    if not 1<=int(c['max_epochs'])<=180 or not 1<=int(c['patience'])<=25:raise ValueError('Undeclared budget')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<4 or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2) or not all(np.isfinite(v).all() for v in (y,parent,query_parent)):
        raise ValueError('Invalid fit/parent domain')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Bad inner labels')
        epochs=int(c['max_epochs'])
    else:
        if any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Refit recipe changed')
        epochs=int(selected_settings['epochs'])
        if not 0<=epochs<=c['max_epochs']:raise ValueError('Invalid frozen epoch')
    torch.manual_seed(int(seed));rng=np.random.default_rng(seed);prep=Preprocessor(x,names,c['n_bins'])
    target=y[:,1]-parent[:,1] if c['origin']=='residual' else y[:,1]
    center=0. if c['origin']=='residual' else float(np.median(target));scale=max(float(target.std()),1e-4)
    tx=torch.from_numpy(prep.transform(x));ty=torch.from_numpy(((target-center)/scale).astype('float32'))
    field_order,information=fit_field_order(prep,x,target,c['ordering'],seed)
    raw=initial_raw((target-center)/scale)
    if c['origin']=='residual':raw[0]=0. # iteration0 exact parent; tails retain positive gaps
    nc={**c,'initial_raw':raw,'field_order':field_order,'fit_field_information':information}
    net=QuantileNet(prep.output_dim,nc);model=QuantilePCModel(nc,prep,center,scale,net)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    curves=[];best=float('inf');state=None;chosen=0;stale=0;median_only=c['objective']=='median'
    for epoch in range(epochs+1):
        if callback:callback()
        if epoch:
            net.train();order=rng.permutation(len(tx));losses=[]
            for start in range(0,len(tx),c['batch_size']):
                ix=order[start:start+c['batch_size']];opt.zero_grad();q,trace=net(tx[ix])
                loss=pinball(q,ty[ix],median_only).mean()+.2*pinball(trace['initial'],ty[ix],median_only).mean()+.01*trace['energy'][-1].mean()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite quantile objective')
                loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()))
        net.eval()
        with torch.no_grad():
            q,t=net(tx);objective=float(pinball(q,ty,median_only).mean());energy=[float(v.mean()) for v in t['energy']]
        row=dict(epoch=epoch,fit_pinball_objective=objective,fit_time_mae=float(np.abs(model.predict(x,parent)[:,1]-y[:,1]).mean()),
            joint_energy_trajectory=energy,latent_motion=[float(v) for v in t['latent_motion']],
            quantile_motion=[float(v) for v in t['quantile_motion']],minimum_quantile_gap=float(q.diff(dim=1).min()),
            fit_rows=len(x),query_labels_used_for_PC_or_fit=False)
        if epoch:row['training_dropout_composite_loss']=float(np.mean(losses))
        if epoch==0:row.update(fit_field_order=field_order,fit_field_information=information,field_order_not_sample_time=True)
        if selection_y is not None:
            mae=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae']=mae
            if mae<best-1e-7:best=mae;chosen=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if state is not None:net.load_state_dict(state)
    settings={**c,'epochs':chosen if selection_y is not None else epochs,'target_order':['Iron','Time'],
        'Iron_unchanged':True,'positive_increment_quantiles':True,'fit_prior_rebuilt_each_stage':True,
        'output_statistic':'learned tau=.5 state','PC_joint_latent_and_quantile_states':c['steps']>0,
        'backtracking_is_label_free':True,'outer_K_is_diagnostic_only':True,
        'full_paper_Dream_RSI_RRSI':False,'full_ExcelFormer':False,
        'fit_local_information_order':c['ordering']=='mutual_information','semi_permeable_feature_attention':c['mask'],
        'nominal_spout_token':True,'no_synthetic_augmentation_or_external_weights':True}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
        selected_settings=settings,curves=curves)
