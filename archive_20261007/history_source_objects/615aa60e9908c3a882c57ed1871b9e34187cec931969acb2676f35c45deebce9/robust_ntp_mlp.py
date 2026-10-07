"""RealMLP-TD-S-inspired, from-scratch Time modeling on current fit rows.

References: author standalone mlp.py / preprocessing.py in
https://github.com/dholzmueller/realmlp-td-s_standalone .
This custom implementation changes target links, selection and categorical
missing encoding. No external weights/data, synthetic samples, PC or full-paper
reproduction claim. Network optimization retains NTP/Mish/input scales/group
learning rates and the author's fixed 256-epoch schedule horizon.
"""
import copy, math
import numpy as np
import torch
from torch import nn
from model_common import threads

DEFAULTS=dict(origin='direct',link='log',objective='coordinate_mse',smooth_clip=True,
              learned_scale=True,width=256,layers=3,batch_size=256,max_epochs=256,
              base_lr=.07)

class RobustPrep:
    def __init__(self,x,names,smooth_clip=True):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=22 or len(names)!=22 or len(set(names))!=22 or 'spout_no' not in names:
            raise ValueError('Official fields required')
        self.names=list(names);self.cat=names.index('spout_no');self.numeric=[i for i in range(22) if i!=self.cat]
        self.smooth_clip=bool(smooth_clip)
        z=x[:,self.numeric];z=np.where(np.isfinite(z),z,np.nan)
        self.center=np.array([np.nanmedian(c) if np.isfinite(c).any() else 0. for c in z.T])
        z=np.where(np.isfinite(z),z,self.center)
        spread=np.quantile(z,.75,axis=0)-np.quantile(z,.25,axis=0)
        spread=np.where(spread>0,spread,.5*(z.max(0)-z.min(0)))
        self.factor=np.divide(1.,spread,out=np.zeros_like(spread),where=spread>0)
        self.levels=np.unique(x[np.isfinite(x[:,self.cat]),self.cat]).tolist()
        self.output_dim=21+len(self.levels)+1
    def transform(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=22: raise ValueError('Expected Nx22 inputs')
        z=x[:,self.numeric];z=np.where(np.isfinite(z),z,self.center)
        z=(z-self.center)*self.factor
        if self.smooth_clip: z=z/np.hypot(1.,z/3.)
        cat=np.zeros((len(x),len(self.levels)+1));lookup={v:i for i,v in enumerate(self.levels)}
        for i,v in enumerate(x[:,self.cat]): cat[i,lookup.get(v,len(self.levels))]=1.
        ans=np.c_[z,cat].astype('float32')
        if not np.isfinite(ans).all(): raise FloatingPointError('Nonfinite transformed inputs')
        return ans

class NTPLinear(nn.Module):
    def __init__(self,inp,out,zero=False):
        super().__init__();self.inp=inp
        self.weight=nn.Parameter(torch.randn(inp,out)*(0. if zero else 1.))
        self.bias=nn.Parameter(torch.randn(1,out)*(0. if zero else 1.))
    def forward(self,x): return x@self.weight/math.sqrt(self.inp)+self.bias

class DenseNTP(nn.Module):
    def __init__(self,d,c):
        super().__init__();self.scale=nn.Parameter(torch.ones(d),requires_grad=c['learned_scale'])
        self.blocks=nn.ModuleList([NTPLinear(d if i==0 else c['width'],c['width']) for i in range(c['layers'])])
        self.head=NTPLinear(c['width'],1,zero=True)
    def forward(self,x):
        x=x*self.scale
        for b in self.blocks: x=nn.functional.mish(b(x))
        return self.head(x)[:,0]

def parameter_groups(net):
    blocks=list(net.blocks)+[net.head]
    return [dict(params=[net.scale] if net.scale.requires_grad else [],lr=0.,role='input_scale'),
            dict(params=[b.weight for b in blocks],lr=0.,role='ntp_weights'),
            dict(params=[b.bias for b in blocks],lr=0.,role='biases')]

def rate_value(epoch,batch,n_batches,c):
    # Preserve ORIGINAL max_epochs horizon on fixed-epoch outer refit.
    t=((epoch-1)*n_batches+batch)/(c['max_epochs']*n_batches)
    return c['base_lr']*(.5-.5*math.cos(2*math.pi*math.log2(1+15*t)))

class RobustNTPModel:
    def __init__(self,c,prep,center,scale,net):
        self.config=c;self.prep=prep;self.center=center;self.scale=scale;self.net=net
    def predict(self,x,parent=None):
        threads();parent=np.asarray(parent,float)
        if parent.shape!=(len(x),2) or not np.isfinite(parent).all(): raise ValueError('Matched finite parent required')
        self.net.eval();tx=torch.from_numpy(self.prep.transform(x));values=[]
        with torch.no_grad():
            for start in range(0,len(tx),256): values.append(self.net(tx[start:start+256]).numpy().astype(float))
        z=np.concatenate(values) if values else np.empty(0);time=self.center+self.scale*z
        if self.config['link']=='log': time=np.exp(np.clip(time,-10,12))
        if self.config['origin']=='residual': time=time+parent[:,1]
        out=parent.copy();out[:,1]=time;return out
    def save(self,path):
        torch.save(dict(config=self.config,prep=self.prep.__dict__,center=self.center,scale=self.scale,state=self.net.state_dict()),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False)
        prep=RobustPrep.__new__(RobustPrep);prep.__dict__.update(v['prep'])
        net=DenseNTP(prep.output_dim,v['config']);net.load_state_dict(v['state'])
        return cls(v['config'],prep,v['center'],v['scale'],net)

def loss_value(model,z,coordinate_truth,physical_truth,parent_time):
    c=model.config
    if c['objective']=='coordinate_mse': return (z-coordinate_truth).square().mean()
    time=model.center+model.scale*z
    if c['link']=='log': time=torch.exp(torch.clamp(time,-10,12))
    if c['origin']=='residual': time=time+parent_time
    # Exact physical Time absolute risk, scaled solely by current-fit target std.
    return (time-physical_truth).abs().mean()/model.scale

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None): raise ValueError('Inner selection OR fixed refit')
    if set(config)-set(DEFAULTS): raise ValueError('Unknown configuration')
    c={**DEFAULTS,**config}
    if c['origin'] not in ('direct','residual') or c['link'] not in ('log','physical') or c['objective'] not in ('coordinate_mse','physical_l1'):
        raise ValueError('Undeclared origin/objective')
    if c['origin']=='residual' and c['link']!='physical': raise ValueError('Residual is not log residual')
    if c['width']!=256 or c['layers']!=3 or c['batch_size']!=256 or c['base_lr']!=.07: raise ValueError('No capacity or rate grid')
    if not 1<=int(c['max_epochs'])<=256: raise ValueError('Budget outside range')
    if type(c['learned_scale'])!=bool or type(c['smooth_clip'])!=bool: raise ValueError('Boolean mechanism controls required')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<4 or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2) or not all(np.isfinite(v).all() for v in (y,parent,query_parent)) or (y<=0).any():
        raise ValueError('Invalid positive fit data/parents')
    if selection_y is None:
        if any(selected_settings[k]!=c[k] for k in DEFAULTS): raise ValueError('Frozen recipe changed')
        epochs=int(selected_settings['epochs'])
        if not 0<=epochs<=c['max_epochs']: raise ValueError('Invalid fixed epoch')
    else:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all(): raise ValueError('Bad inner labels')
        epochs=int(c['max_epochs'])
    torch.manual_seed(int(seed));rng=np.random.default_rng(seed)
    prep=RobustPrep(x,names,c['smooth_clip']);tx=torch.from_numpy(prep.transform(x))
    target=y[:,1]-parent[:,1] if c['origin']=='residual' else y[:,1]
    coordinate=np.log(target) if c['link']=='log' else target
    center=0. if c['origin']=='residual' else float(coordinate.mean())
    scale=max(float(coordinate.std()),1e-4)
    net=DenseNTP(prep.output_dim,c);model=RobustNTPModel(c,prep,center,scale,net)
    ty=torch.tensor((coordinate-center)/scale,dtype=torch.float32)
    py=torch.tensor(y[:,1],dtype=torch.float32);pt=torch.tensor(parent[:,1],dtype=torch.float32)
    opt=torch.optim.Adam(parameter_groups(net),betas=(.9,.95));curves=[];best=float('inf');best_epoch=0;state=None
    n_batches=math.ceil(len(x)/c['batch_size'])
    for epoch in range(epochs+1):
        if callback: callback()
        losses=[];rates=[]
        if epoch:
            net.train();order=rng.permutation(len(x))
            for batch,start in enumerate(range(0,len(x),c['batch_size'])):
                ix=order[start:start+c['batch_size']];lr=rate_value(epoch,batch,n_batches,c)
                for group,factor in zip(opt.param_groups,(6.,1.,.1)): group['lr']=lr*factor
                opt.zero_grad(set_to_none=True);loss=loss_value(model,net(tx[ix]),ty[ix],py[ix],pt[ix])
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                loss.backward();opt.step();losses.append(float(loss.detach()));rates.append(lr)
        pred=model.predict(x,parent);row=dict(epoch=epoch,fit_time_mae=float(np.abs(pred[:,1]-y[:,1]).mean()),
          fit_rows=len(x),fit_target_center=center,fit_target_scale=scale,input_scale_min=float(net.scale.detach().min()),
          input_scale_max=float(net.scale.detach().max()),query_labels_used_for_fit=False,
          fixed_schedule_horizon=c['max_epochs'],objective=c['objective'])
        if losses: row.update(training_objective=float(np.mean(losses)),base_lr_first=rates[0],base_lr_last=rates[-1])
        if selection_y is not None:
            error=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae']=error
            if error<best-1e-7: best=error;best_epoch=epoch;state=copy.deepcopy(net.state_dict())
        curves.append(row)
    if state is not None: net.load_state_dict(state)
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs,'target_order':['Iron','Time'],
      'Iron_unchanged':True,'fit_statistics_rebuilt':True,'ntp_parameterization':True,'Mish':True,
      'input_scale_lr_multiplier':6.,'bias_lr_multiplier':.1,'adam_betas':[.9,.95],
      'query_labels_used_for_fit_refit_schedule':False,'no_PC_in_this_branch':True,
      'full_RealMLP_or_Dream_RSI':False,'schedule_horizon_not_selected_epoch':True}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings=settings,curves=curves)
