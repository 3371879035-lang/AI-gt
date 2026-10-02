"""Repair: share FC tensors only; stage-local BN with optional fit-population calibration.

Primary architecture: Arik/Pfister, arxiv.org/abs/1908.07442. Four computational
decision steps, whole-field sparsemax masks and shared/step-specific GLUs.
This is not a time sequence, an external pretrained TabNet, or a full paper
reproduction. Current-fit standardization/nominal onehot/physical-L1 are custom.
"""
import copy,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from model_common import Preprocessor,threads
from projection_ridge_response import TIME_FIELDS

DEFAULTS=dict(target='time',origin='direct',field_schema='time',mask='sparse',
    reuse_prior=True,precise_BN=True,decision_width=24,attention_width=24,steps=4,gamma=1.5,
    entropy_cost=.001,lr=.006,weight_decay=1e-5,batch_size=128,
    virtual_batch_size=32,max_epochs=200,patience=35)


def sparsemax(z):
    shifted=z-z.max(dim=-1,keepdim=True).values
    ordered=shifted.sort(dim=-1,descending=True).values
    k=torch.arange(1,z.shape[-1]+1,device=z.device,dtype=z.dtype)
    cumulative=ordered.cumsum(-1)
    support=1+k*ordered>cumulative
    size=support.sum(-1,keepdim=True).clamp_min(1)
    tau=(cumulative.gather(-1,size-1)-1)/size
    return (shifted-tau).clamp_min(0)


class GhostBN(nn.Module):
    def __init__(self,width,virtual_batch):
        super().__init__();self.bn=nn.BatchNorm1d(width,momentum=.02);self.virtual_batch=virtual_batch
        self.calibrating=False;self.register_buffer('precise_updates',torch.zeros((),dtype=torch.long))
    def forward(self,x):
        if self.calibrating:
            # One entire current-fit population, no labels or query rows.
            with torch.no_grad():
                self.bn.running_mean.copy_(x.mean(0))
                self.bn.running_var.copy_(x.var(0,unbiased=False))
                self.precise_updates.add_(1)
            return F.batch_norm(x,self.bn.running_mean,self.bn.running_var,
                self.bn.weight,self.bn.bias,training=False,eps=self.bn.eps)
        if not self.training:return self.bn(x)
        out=[]
        for q in x.chunk(max(1,math.ceil(len(x)/self.virtual_batch))):
            # A final singleton fit minibatch cannot estimate variance.
            if len(q)==1:
                out.append(F.batch_norm(q,self.bn.running_mean,self.bn.running_var,
                    self.bn.weight,self.bn.bias,training=False,eps=self.bn.eps))
            else:out.append(self.bn(q))
        return torch.cat(out)


class GLU(nn.Module):
    def __init__(self,din,dout,virtual_batch):
        super().__init__();self.linear=nn.Linear(din,2*dout,bias=False)
        self.norm=GhostBN(2*dout,virtual_batch)
        nn.init.xavier_normal_(self.linear.weight)
    def forward(self,x):
        value,gate=self.norm(self.linear(x)).chunk(2,dim=-1)
        return value*gate.sigmoid()


def whole_field_mask(x,mask,numeric):
    if mask.shape!=(len(x),numeric+1):raise ValueError('Numeric plus one nominal field mask required')
    return torch.cat([x[:,:numeric]*mask[:,:numeric],x[:,numeric:]*mask[:,numeric:]],-1)


class SequentialNet(nn.Module):
    def __init__(self,din,numeric,c):
        super().__init__();self.c=c;self.numeric=numeric
        width=c['decision_width']+c['attention_width'];vb=c['virtual_batch_size']
        self.shared=nn.ModuleList([nn.Linear(din,2*width,bias=False),nn.Linear(width,2*width,bias=False)])
        for layer in self.shared:nn.init.xavier_normal_(layer.weight)
        # FC weights shared; affine parameters and running statistics are LOCAL
        # to initial and masked decision stages. Original42 mixed these contexts.
        self.stage_norms=nn.ModuleList([nn.ModuleList([GhostBN(2*width,vb),GhostBN(2*width,vb)])
                                       for _ in range(c['steps']+1)])
        self.independent=nn.ModuleList([nn.ModuleList([GLU(width,width,vb),GLU(width,width,vb)])
                                      for _ in range(c['steps']+1)])
        self.attentive=nn.ModuleList([nn.Sequential(nn.Linear(c['attention_width'],numeric+1,bias=False),
            GhostBN(numeric+1,vb)) for _ in range(c['steps'])])
        self.head=nn.Linear(c['decision_width'],1)
        nn.init.normal_(self.head.weight,std=.05);nn.init.zeros_(self.head.bias)
    def transform(self,x,index):
        value,gate=self.stage_norms[index][0](self.shared[0](x)).chunk(2,-1)
        v=value*gate.sigmoid()
        value,gate=self.stage_norms[index][1](self.shared[1](v)).chunk(2,-1)
        v=(v+value*gate.sigmoid())*math.sqrt(.5)
        for layer in self.independent[index]:v=(v+layer(v))*math.sqrt(.5)
        return v
    def calibrate_fit(self,tx):
        self.eval()
        if not self.c['precise_BN']:return
        norms=[m for m in self.modules() if isinstance(m,GhostBN)]
        before=[int(m.precise_updates) for m in norms]
        try:
            for m in norms:m.calibrating=True
            with torch.no_grad():self(tx)
        finally:
            for m in norms:m.calibrating=False
        if any(int(m.precise_updates)!=n+1 for m,n in zip(norms,before)):
            raise RuntimeError('Fit calibration must visit each stage-local BN once')
    def forward(self,x):
        c=self.c;nd=c['decision_width'];context=self.transform(x,0)[:,nd:]
        prior=torch.ones(len(x),self.numeric+1,device=x.device,dtype=x.dtype)
        decisions=[];masks=[];priors=[]
        for i in range(c['steps']):
            priors.append(prior)
            logits=self.attentive[i](context)*prior
            if c['mask']=='sparse':mask=sparsemax(logits)
            elif c['mask']=='dense':mask=logits.softmax(-1)
            else:mask=torch.ones_like(logits)/(self.numeric+1)
            v=self.transform(whole_field_mask(x,mask,self.numeric),i+1)
            decisions.append(v[:,:nd].relu());context=v[:,nd:];masks.append(mask)
            if c['reuse_prior']:prior=prior*(c['gamma']-mask)
        h=torch.stack(decisions,1).sum(1)/math.sqrt(c['steps'])
        return self.head(h).squeeze(-1),torch.stack(masks,1),torch.stack(priors,1)


class SequentialModel:
    def __init__(self,net,c,prep,columns,numeric,center,scale,physical_scale,enabled=True):
        self.net=net;self.config=c;self.prep=prep;self.columns=columns;self.numeric=numeric
        self.center=center;self.scale=scale;self.physical_scale=physical_scale;self.enabled=enabled
        self.target_index=1 if c['target']=='time' else 0
    def transformed(self,x):return self.prep.transform(x)[:,self.columns].copy()
    def physical(self,t,parent_target):
        if self.config['origin']=='residual':return (parent_target+self.scale*t).clamp_min(1e-3)
        return (self.center+self.scale*t.clamp(-8,8)).exp()
    def predict(self,x,parent=None):
        threads()
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():
            raise ValueError('Finite matching parent required')
        out=np.asarray(parent,float).copy()
        if not self.enabled:return out
        self.net.eval();tx=self.transformed(x);values=[]
        with torch.no_grad():
            for k in range(0,len(tx),128):
                t,_,_=self.net(torch.from_numpy(tx[k:k+128]))
                values.append(self.physical(t,torch.tensor(parent[k:k+128,self.target_index],dtype=torch.float32)).numpy())
        out[:,self.target_index]=np.concatenate(values) if values else np.empty(0)
        return out
    def diagnostics(self,x,y,parent):
        self.net.eval()
        with torch.no_grad():
            _,m,p=self.net(torch.from_numpy(self.transformed(x[:128])))
            return dict(target=self.config['target'],enabled=self.enabled,
                fit_target_MAE=float(np.abs(self.predict(x,parent)[:,self.target_index]-y[:,self.target_index]).mean()),
                mask_active_fields_by_step=(m>1e-7).float().sum(-1).mean(0).tolist(),
                mask_variation_across_rows=m.std(0,unbiased=False).mean(-1).tolist(),
                mask_mean_by_step=m.mean(0).tolist(),mask_mass_max_error=float((m.sum(-1)-1).abs().max()),
                reuse_prior_mean_by_step=p.mean((0,2)).tolist(),
                shared_GLU_weight_norm=[float(g.weight.norm()) for g in self.net.shared],
                head_weight_norm=float(self.net.head.weight.norm()),
                precise_fit_BN_updates=[int(v.precise_updates) for v in self.net.modules() if isinstance(v,GhostBN)],
                shared_FC_stage_local_BN=True,fit_population_BN_calibration=self.config['precise_BN'],
                BN_update_counts=[int(v.bn.num_batches_tracked) for v in self.net.modules() if isinstance(v,GhostBN)],
                decision_steps_not_sample_time=True,no_query_BN_updates=True,nominal_one_shared_mask=True)
    def save(self,path):
        torch.save(dict(state=self.net.state_dict(),config=self.config,prep=self.prep.__dict__,
            columns=self.columns,numeric=self.numeric,center=self.center,scale=self.scale,
            physical_scale=self.physical_scale,enabled=self.enabled),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(v['prep'])
        net=SequentialNet(len(v['columns']),v['numeric'],v['config']);net.load_state_dict(v['state'])
        return cls(net,v['config'],prep,v['columns'],v['numeric'],v['center'],v['scale'],v['physical_scale'],v['enabled'])


def objective(model,tx,truth,parent_target):
    t,m,_=model.net(tx)
    risk=(model.physical(t,parent_target)-truth).abs().mean()/model.physical_scale
    entropy=-(m*m.clamp_min(1e-8).log()).sum(-1).mean()
    cost=model.config['entropy_cost']*entropy
    return risk+cost,dict(physical_target_L1=float(risk.detach()),mask_entropy=float(entropy.detach()),
                          mask_entropy_cost=float(cost.detach()))


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner labels OR fixed refit required')
    if set(config)-set(DEFAULTS):raise ValueError('Unregistered config')
    c={**DEFAULTS,**config}
    if selected_settings is not None:c.update({k:selected_settings[k] for k in DEFAULTS if k in selected_settings})
    epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if c['target'] not in ['time','iron'] or c['origin'] not in ['direct','residual'] or c['mask'] not in ['sparse','dense','open']:
        raise ValueError('Invalid mechanism')
    if c['field_schema'] not in ['all','time'] or (c['target']=='iron' and c['field_schema']!='all'):
        raise ValueError('Invalid target schema')
    if not 0<=epochs<=300 or not 1<=c['steps']<=6 or not 4<=c['decision_width']<=64 or not 4<=c['attention_width']<=64:
        raise ValueError('Finite architecture budget')
    if not 1<=c['batch_size']<=512 or not 2<=c['virtual_batch_size']<=128 or not 1<=c['patience']<=300:
        raise ValueError('Invalid minibatch budget')
    if not isinstance(c['precise_BN'],bool):raise ValueError('Boolean fit-BN mechanism required')
    if not isinstance(c['reuse_prior'],bool) or not 1<=c['gamma']<=2 or not np.isfinite(c['gamma']):raise ValueError('Invalid prior')
    if not np.isfinite(c['lr']) or c['lr']<=0 or not all(np.isfinite(c[k]) and c[k]>=0 for k in ['weight_decay','entropy_cost']):
        raise ValueError('Invalid fit risk')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<4 or x.shape!=(len(x),22) or y.shape!=(len(x),2) or parent.shape!=y.shape or query_x.shape!=(len(query_x),22) or query_parent.shape!=(len(query_x),2):
        raise ValueError('Wrong input scope')
    if not all(np.isfinite(v).all() for v in (x,y,parent,query_x,query_parent)) or (y<=0).any():raise ValueError('Finite positive fit targets required')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Invalid inner labels')
    torch.manual_seed(seed);rng=np.random.default_rng(seed);prep=Preprocessor(x,names,0)
    numeric=[i for i,j in enumerate(prep.num_indices) if c['field_schema']=='all' or names[j] in TIME_FIELDS]
    columns=numeric+list(range(21,prep.output_dim));nnum=len(numeric);ti=1 if c['target']=='time' else 0
    residual=c['origin']=='residual';target=y[:,ti]-parent[:,ti] if residual else np.log(y[:,ti])
    center=0. if residual else float(np.median(target));scale=max(float(target.std()),1e-3)
    net=SequentialNet(len(columns),nnum,c)
    model=SequentialModel(net,c,prep,columns,nnum,center,scale,max(float(y[:,ti].std()),1e-3))
    tx=torch.from_numpy(model.transformed(x));truth=torch.tensor(y[:,ti],dtype=torch.float32)
    pt=torch.tensor(parent[:,ti],dtype=torch.float32);opt=torch.optim.Adam(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    model.net.calibrate_fit(tx);curves=[dict(epoch=0,fit_target_MAE=float(np.abs(model.predict(x,parent)[:,ti]-y[:,ti]).mean()),
        sequential_attention=model.diagnostics(x,y,parent))]
    best=copy.deepcopy(net.state_dict());best_epoch=0;stale=0;best_enabled=True
    if selection_y is not None:
        best_loss=float(np.abs(model.predict(query_x,query_parent)[:,ti]-selection_y[:,ti]).mean())
        curves[0]['selection_target_MAE']=best_loss
        if residual:
            identity=float(np.abs(query_parent[:,ti]-selection_y[:,ti]).mean())
            curves[0]['parent_identity_selection_target_MAE']=identity
            if identity<=best_loss:best_loss=identity;best_enabled=False
    for epoch in range(1,epochs+1):
        if callback is not None:callback()
        net.train();notes=[]
        for ids in np.array_split(rng.permutation(len(x)),max(1,math.ceil(len(x)/c['batch_size']))):
            opt.zero_grad(set_to_none=True);loss,note=objective(model,tx[ids],truth[ids],pt[ids]);notes.append(note)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite objective')
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
        net.calibrate_fit(tx);row=dict(epoch=epoch,**{k:float(np.mean([n[k] for n in notes])) for k in notes[0]})
        row['sequential_attention']=model.diagnostics(x,y,parent)
        if selection_y is not None:
            error=float(np.abs(model.predict(query_x,query_parent)[:,ti]-selection_y[:,ti]).mean())
            row['selection_target_MAE']=error
            if error<best_loss-1e-10:
                best_loss=error;best_epoch=epoch;best=copy.deepcopy(net.state_dict());stale=0;best_enabled=True
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if selection_y is not None:net.load_state_dict(best)
    model.enabled=best_enabled if selection_y is not None else bool(selected_settings.get('enabled',True))
    if not model.enabled and not residual:raise ValueError('Identity requires residual origin')
    curves[-1]['chosen_checkpoint_attention']=model.diagnostics(x,y,parent)
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs,'enabled':model.enabled,
        'current_fit_only':True,'query_BN_training':False,'inner_selection_uses_target_MAE':True,
        'chosen_origin':'selected_sequential_attention' if model.enabled else 'parent_identity',
        'shared_FC_stage_local_BN':True,'fit_BN_stats_never_query':True,
        'not_full_TabNet_Dream_RSI_RRSI':True,'computational_steps_not_sample_chronology':True}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
        selected_settings=settings,curves=curves)
