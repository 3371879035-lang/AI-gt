"""Independent Time regression: learned conditional Laplace expert mixture.

Uses the lawful historical Time field recipe and positive log parameterization.
Four experts specialize via current-fit conditional density responsibilities;
deployment computes the mixture median, never a weighted mean of medians.
No external weights, deployment teacher, query labels or official-score fitting.
"""
import copy
import numpy as np
import torch
from torch import nn
from model_common import Preprocessor,threads
from partition_attention import TokenBlock

TIME_FIELDS=('total_press_diff','upper_press_diff','lower_press_diff',
 'furnace_throat_temp','hot_air_temp','coal_rate','all_quality',
 'air_press_ratio','spout_no','coke_rate')
DEFAULTS=dict(gate='mlp',shared_body=False,experts=4,width=32,depth=3,
 n_bins=4,component_scale=.5,density_weight=.2,balance_weight=.005,
 lr=.001,weight_decay=.01,batch_size=128,max_epochs=180,patience=30)


def laplace_cdf(q,loc,scale):
    d=(q-loc)/scale
    return torch.where(d<0,.5*torch.exp(d.clamp(-60,0)),
                       1-.5*torch.exp((-d).clamp(-60,0)))


class _MixtureMedian(torch.autograd.Function):
    @staticmethod
    def forward(ctx,loc,scale,prob):
        if bool((scale<=0).any()) or not bool(torch.isfinite(loc).all()):
            raise ValueError('Invalid mixture components')
        left=(loc-30*scale).min(1,keepdim=True).values
        right=(loc+30*scale).max(1,keepdim=True).values
        for _ in range(48):
            middle=(left+right)/2
            less=(prob*laplace_cdf(middle,loc,scale)).sum(1,keepdim=True)<.5
            left=torch.where(less,middle,left);right=torch.where(less,right,middle)
        q=(left+right)/2;ctx.save_for_backward(q,loc,scale,prob)
        return q[:,0]

    @staticmethod
    def backward(ctx,grad):
        q,loc,scale,prob=ctx.saved_tensors;d=(q-loc)/scale
        density=.5*torch.exp(-d.abs())/scale
        total=(prob*density).sum(1,keepdim=True).clamp_min(1e-9)
        g=grad[:,None]/total
        return g*prob*density,g*prob*d*density,-g*laplace_cdf(q,loc,scale)


def mixture_median(loc,scale,prob):return _MixtureMedian.apply(loc,scale,prob)


class Expert(nn.Module):
    def __init__(self,din,c):
        super().__init__();layers=[];previous=din
        for _ in range(c['depth']):
            layers.extend((nn.Linear(previous,c['width']),nn.GELU()));previous=c['width']
        self.body=nn.Sequential(*layers);self.head=nn.Linear(previous,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)


class MixtureNet(nn.Module):
    def __init__(self,din,num_fields,c):
        super().__init__();self.c=c;self.num_fields=num_fields;self.g=c['n_bins']+1
        self.experts=nn.ModuleList([Expert(din,c) for _ in range(c['experts'])])
        # Construct both gating mechanisms in all arms so uniform/MLP controls
        # and shared/independent body controls have bitwise same initialization.
        self.gate_mlp=nn.Sequential(nn.Linear(din,32),nn.GELU(),nn.Linear(32,c['experts']))
        w=16
        self.maps=nn.ModuleList([nn.Linear(self.g,w) for _ in range(num_fields)])
        self.cat=nn.Linear(din-num_fields*self.g,w)
        self.ids=nn.Parameter(torch.randn(1,num_fields+1,w)*.02)
        self.cls=nn.Parameter(torch.zeros(1,1,w))
        self.block=TokenBlock(w,2);self.gate_attention=nn.Linear(w,c['experts'])
        with torch.no_grad():
            for i,e in enumerate(self.experts):e.head.bias.fill_(c['expert_centers'][i])

    def components(self,x):
        shared=self.experts[0].body(x) if self.c['shared_body'] else None
        loc=torch.cat([e.head(shared if shared is not None else e.body(x)) for e in self.experts],1)
        if self.c['gate']=='uniform':logits=torch.zeros_like(loc)
        elif self.c['gate']=='mlp':logits=self.gate_mlp(x)
        elif self.c['gate']=='attention':
            g=self.g
            t=torch.stack([m(x[:,i*g:(i+1)*g]) for i,m in enumerate(self.maps)]+[self.cat(x[:,self.num_fields*g:])],1)+self.ids
            t=self.block(torch.cat([self.cls.expand(len(x),-1,-1),t],1))
            logits=self.gate_attention(t[:,0])
        else:raise ValueError('Unknown gate')
        prob=logits.softmax(1);scale=torch.full_like(loc,float(self.c['component_scale']))
        return loc,scale,prob

    def predict_normalized(self,x):
        loc,s,p=self.components(x)
        return mixture_median(loc,s,p)

    def fit_loss(self,x,truth,logcenter,logscale,physical_scale):
        loc,s,p=self.components(x)
        z=(truth.log()-logcenter)/logscale
        component_logp=-(z[:,None]-loc).abs()/s-torch.log(2*s)
        joint=component_logp+p.clamp_min(1e-12).log()
        nll=-torch.logsumexp(joint,1).mean()
        responsibility=joint.softmax(1)
        median=mixture_median(loc,s,p)
        physical=(logcenter+logscale*median.clamp(-8,8)).exp()
        physical_loss=(physical-truth).abs().mean()/physical_scale
        average_gate=p.mean(0)
        balance=(average_gate*(average_gate.clamp_min(1e-12)*p.shape[1]).log()).sum()
        loss=physical_loss+self.c['density_weight']*nll+self.c['balance_weight']*balance
        return loss,dict(normalized_physical_L1=float(physical_loss.detach()),
            conditional_log_NLL=float(nll.detach()),
            gate_entropy=float(-(p*p.clamp_min(1e-12).log()).sum(1).mean().detach()),
            responsibility_entropy=float(-(responsibility*responsibility.clamp_min(1e-12).log()).sum(1).mean().detach()),
            average_gate=average_gate.detach().tolist(),
            average_fit_responsibility=responsibility.mean(0).detach().tolist(),
            expert_location_spread=float(loc.std(1,unbiased=False).mean().detach()),
            conditional_balance_KL=float(balance.detach()))


class MedianExpertModel:
    def __init__(self,net,c,prep,columns,num_fields,center,scale):
        self.net=net;self.config=c;self.prep=prep;self.columns=columns;self.num_fields=num_fields
        self.center=center;self.scale=scale
    def transform(self,x):return self.prep.transform(x)[:,self.columns]
    def predict(self,x,parent=None):
        if parent is None or np.asarray(parent).shape!=(len(x),2):raise ValueError('Legal matching Iron parent required')
        threads();self.net.eval();out=np.asarray(parent,float).copy()
        with torch.no_grad():
            z=self.net.predict_normalized(torch.from_numpy(self.transform(x))).numpy()
        out[:,1]=np.exp(self.center+self.scale*np.clip(z,-8,8))
        return out
    def diagnostics(self,x):
        self.net.eval()
        with torch.no_grad():
            loc,s,p=self.net.components(torch.from_numpy(self.transform(x)))
            median=mixture_median(loc,s,p)
            residual=(p*laplace_cdf(median[:,None],loc,s)).sum(1)-.5
            return dict(max_CDF_median_residual=float(residual.abs().max()),
                mean_gate=p.mean(0).tolist(),mixture_median_vs_weighted_locations=float((median-(p*loc).sum(1)).abs().mean()))
    def save(self,path):
        torch.save(dict(state=self.net.state_dict(),config=self.config,prep=self.prep.__dict__,
            columns=self.columns,num_fields=self.num_fields,center=self.center,scale=self.scale),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(v['prep'])
        net=MixtureNet(len(v['columns']),v['num_fields'],v['config']);net.load_state_dict(v['state'])
        return cls(net,v['config'],prep,v['columns'],v['num_fields'],v['center'],v['scale'])


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Innerselection OR fixedrefit only')
    if set(config)-set(DEFAULTS):raise ValueError('Unregistered config')
    c={**DEFAULTS,**config}
    if selected_settings is not None:c.update({k:selected_settings[k] for k in DEFAULTS if k in selected_settings})
    if c['gate'] not in ('mlp','uniform','attention') or c['experts']!=4 or c['component_scale']<=0:raise ValueError('Invalid frozen mechanism')
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<3 or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Bad fit labels')
    epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 1<=epochs<=350:raise ValueError('Invalid budget')
    torch.manual_seed(seed);rng=np.random.default_rng(seed);prep=Preprocessor(x,names,c['n_bins'])
    g=c['n_bins']+1;numeric=[i for i,j in enumerate(prep.num_indices) if names[j] in TIME_FIELDS]
    columns=[i*g+k for i in numeric for k in range(g)]+list(range(21*g,prep.output_dim))
    logy=np.log(y[:,1]);center=float(np.median(logy));scale=max(float(logy.std()),1e-4)
    c['expert_centers']=np.quantile((logy-center)/scale,[.125,.375,.625,.875]).tolist()
    net=MixtureNet(len(columns),len(numeric),c);model=MedianExpertModel(net,c,prep,columns,len(numeric),center,scale)
    tx=torch.from_numpy(model.transform(x));ty=torch.tensor(y[:,1],dtype=torch.float32)
    physical_scale=max(float(y[:,1].std()),1e-3)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    state=None;best=float('inf');best_epoch=0;stale=0;curves=[]
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Badinnerlabels')
    for epoch in range(1,epochs+1):
        if callback:callback()
        net.train();order=rng.permutation(len(x));stats=[];losses=[]
        for start in range(0,len(x),c['batch_size']):
            ix=order[start:start+c['batch_size']];opt.zero_grad()
            loss,st=net.fit_loss(tx[ix],ty[ix],center,scale,physical_scale)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite mixtureloss')
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();stats.append(st);losses.append(float(loss.detach()))
        row=dict(epoch=epoch,training_objective=float(np.mean(losses)))
        for k in stats[0]:row[k]=np.mean([s[k] for s in stats],axis=0).tolist()
        if selection_y is not None:
            pred=model.predict(query_x,query_parent);valid=float(np.abs(pred[:,1]-selection_y[:,1]).mean());row['selection_Time_MAE']=valid
            if valid<best-1e-7:best=valid;best_epoch=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if state is not None:net.load_state_dict(state)
    curves[-1]['chosen_checkpoint_diagnostics_on_fit']=model.diagnostics(x)
    settings={**{k:c[k] for k in DEFAULTS},'epochs':best_epoch if selection_y is not None else epochs,
        'parent_Iron_unchanged':True,'parent_Time_used_for_learning':False,
        'target_order':['Iron','Time'],'fit_only_expert_centers_rebuilt':True,
        'output_statistic':'positive monotone transform of conditional Laplace mixture median'}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
                selected_settings=settings,curves=curves)
