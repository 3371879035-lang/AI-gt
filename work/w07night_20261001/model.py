"""W07b conditional component mixer with optional target-risk predictive coding.

The confirmed zero-step mixer is unchanged from g01/g02.  A g03 risk-PC child
adds a separate risk estimator trained only on training labels to predict each
frozen component's scale-free absolute error from inference-available context.
At inference no target is accepted: PC can only move bounded mixture logits to
lower predicted component risk while remaining anchored to the confirmed prior.
"""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

BASE_WEIGHTS = (0.35, 0.15, 0.50)
RISK_LOG_CLIP = 0.08


def _validate_components(c, parent):
    c=np.asarray(c,float);p=np.asarray(parent,float)
    if c.ndim!=2 or c.shape[1]!=3 or p.shape!=(len(c),):raise ValueError('Expected [n,3] components and [n] parent')
    if not np.isfinite(c).all() or not np.isfinite(p).all() or (c<=0).any() or (p<=0).any():raise ValueError('Bad mixture inputs')
    expected=c@np.asarray(BASE_WEIGHTS,float)
    if not np.allclose(expected,p,rtol=0,atol=2e-5):raise ValueError('Components do not reconstruct W07b parent')
    return c,p


class ConditionalMixerPC(nn.Module):
    def __init__(self,n,groups,attention=False,risk_pc=False):
        super().__init__();self.n=n;self.groups=groups;self.attention=attention;self.risk_pc=risk_pc
        assert sorted(j for g in groups for j in g)==list(range(n)) and len(groups)==4
        self.context=nn.Sequential(nn.Linear(n+3,12),nn.Tanh(),nn.Linear(12,8),nn.Tanh())
        self.prior=nn.Linear(8,3)
        nn.init.zeros_(self.prior.weight);nn.init.zeros_(self.prior.bias)
        self.decoder=nn.Sequential(nn.Linear(7,8),nn.Tanh(),nn.Linear(8,3))
        with torch.no_grad():
            self.decoder[-1].weight[:,4:].zero_()
        self.attn=nn.Sequential(nn.Linear(11,8),nn.Tanh(),nn.Linear(8,3)) if attention else None
        if self.attn:
            nn.init.zeros_(self.attn[-1].weight);nn.init.zeros_(self.attn[-1].bias)
        self.risk_context=nn.Sequential(nn.Linear(3,8),nn.Tanh(),nn.Linear(8,6),nn.Tanh()) if risk_pc else None
        self.risk_head=nn.Linear(6,3) if risk_pc else None
        if self.risk_head:
            nn.init.zeros_(self.risk_head.weight);nn.init.zeros_(self.risk_head.bias)
        self.register_buffer('base_weights',torch.tensor(BASE_WEIGHTS,dtype=torch.float32))

    def observations(self,x):
        return torch.stack([x[:,g].mean(1) for g in self.groups],1)

    def disagreement(self,components,parent):
        return torch.clamp(torch.log(components/parent[:,None]),-RISK_LOG_CLIP,RISK_LOG_CLIP)

    def precision(self,x,d):
        if self.attn is None:return x.new_ones((len(x),3))
        q=self.observations(x)
        v=torch.stack([(x[:,g]**2).mean(1) for g in self.groups],1)
        return .5+1.5*torch.softmax(self.attn(torch.cat([q,v,d],1)),1)

    def weights(self,state):
        u=.04*torch.tanh(state);u=u-u.mean(1,keepdim=True)
        return self.base_weights.to(state.dtype)[None]+u

    def disagreement_energy(self,q,d,s,s0,w):
        pred=self.decoder(torch.cat([q,s],1))
        return .5*(w*(d-pred)**2).mean(1)+.25*((s-s0)**2).mean(1)

    def predicted_risk(self,d):
        if self.risk_head is None:raise RuntimeError('Target-risk head disabled')
        h=self.risk_context(d)
        return torch.sigmoid(self.risk_head(h))

    def risk_energy(self,s,s0,risk):
        expected=(self.weights(s)*risk).sum(1)
        return expected+.25*((s-s0)**2).mean(1)

    def forward(self,x,components,parent,steps=3):
        if not 0<=steps<=8:raise ValueError('Inference budget exceeded')
        q=self.observations(x);d=self.disagreement(components,parent)
        h=self.context(torch.cat([x,d],1));s0=self.prior(h);s=s0
        w=self.precision(x,d);risk=self.predicted_risk(d) if self.risk_pc else None
        def energy(z):
            return self.risk_energy(z,s0,risk) if self.risk_pc else self.disagreement_energy(q,d,z,s0,w)
        with torch.enable_grad():
            if not s.requires_grad:s=s.detach().requires_grad_(True)
            e=energy(s);path=[e]
            for _ in range(steps):
                g=torch.autograd.grad(e.sum(),s,create_graph=self.training,retain_graph=True)[0]
                best=s;eb=e
                for lr in (.5,.25,.125):
                    t=s-lr*g;et=energy(t);take=(et<eb)[:,None]
                    best=torch.where(take,t,best);eb=torch.minimum(eb,et)
                s=best;e=energy(s);path.append(e)
        mix=(self.weights(s)*components).sum(1)
        raw=torch.log(torch.clamp(mix/parent,min=1e-6))
        r=.04*torch.tanh(raw/.04)
        out={'energy':torch.stack(path,1),'precision':w,'state':s,'initial':s0,'weights':self.weights(s),'disagreement':d}
        if risk is not None:out['risk']=risk
        return r,out

    def routing_loss(self,x,components,parent,y):
        d=self.disagreement(components,parent);h=self.context(torch.cat([x,d],1));logits=self.prior(h)
        target=torch.argmin(torch.abs(components-y[:,None]),dim=1)
        return torch.nn.functional.cross_entropy(logits,target)

    def risk_loss(self,components,parent,y):
        d=self.disagreement(components,parent);pred=self.predicted_risk(d)
        target=torch.clamp(torch.abs(torch.log(y[:,None]/components))/RISK_LOG_CLIP,0,1)
        return torch.nn.functional.smooth_l1_loss(pred,target)


def evaluate(m,state,x,parent,components,steps=None):
    c,p=_validate_components(components,parent)
    tx=np.clip((x-np.array(state['mean']))/np.array(state['scale']),-8,8)
    m.eval();tp=torch.tensor(p,dtype=torch.float32);tc=torch.tensor(c,dtype=torch.float32)
    r,a=m(torch.tensor(tx,dtype=torch.float32),tc,tp,steps=state['config']['steps'] if steps is None else steps)
    pred=p*np.exp(r.detach().numpy().astype(float))
    keys=('energy','precision','weights','disagreement','risk')
    return pred,{k:v.detach().numpy() for k,v in a.items() if k in keys}


def fit(x,y,parent,components,groups,config,seed,epochs=None,stop=None):
    torch.set_num_threads(1);torch.manual_seed(seed)
    components,parent=_validate_components(components,parent)
    mean=x.mean(0);scale=np.maximum(x.std(0),1e-6)
    risk_pc=bool(config.get('risk_pc',False))
    state={'mean':mean.tolist(),'scale':scale.tolist(),'groups':groups,'config':config,'n':x.shape[1],'seed':seed,'family':'w07_component_target_risk_pc_g03' if risk_pc else 'w07_component_mixer_pc_g01'}
    m=ConditionalMixerPC(x.shape[1],groups,config.get('attention',False),risk_pc=risk_pc)
    tx=torch.tensor(np.clip((x-mean)/scale,-8,8),dtype=torch.float32)
    yp=torch.tensor(y,dtype=torch.float32);pp=torch.tensor(parent,dtype=torch.float32);cc=torch.tensor(components,dtype=torch.float32)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(seed);curve=[];best=float('inf');chosen=0;last=0

    def measure(ep):
        pred,a=evaluate(m,state,x,parent,components)
        row={'epoch':ep,'train_wmape':float(abs(pred-y).sum()/abs(y).sum()),'energy_start':float(a['energy'][:,0].mean()),'energy_end':float(a['energy'][:,-1].mean()),'weight_mean':a['weights'].mean(0).tolist()}
        if 'risk' in a:row['risk_mean']=a['risk'].mean(0).tolist()
        if stop is not None:
            sx,sy,sp,sc=stop;p,b=evaluate(m,state,sx,sp,sc)
            row.update(stop_wmape=float(abs(p-sy).sum()/abs(sy).sum()),stop_weight_mean=b['weights'].mean(0).tolist())
            if 'risk' in b:row['stop_risk_mean']=b['risk'].mean(0).tolist()
        curve.append(row);return row

    first=measure(0)
    if stop is not None:
        best=min(first['stop_wmape'],float(abs(stop[1]-stop[2]).sum()/abs(stop[1]).sum()))
    total=60 if epochs is None else epochs
    for ep in range(1,total+1):
        m.train()
        for ids in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/256)))):
            r,a=m(tx[ids],cc[ids],pp[ids],config['steps']);pred=pp[ids]*torch.exp(r)
            loss=(pred-yp[ids]).abs().mean()/float(np.mean(y))
            if config.get('aux',0)>0:loss=loss+config['aux']*m.routing_loss(tx[ids],cc[ids],pp[ids],yp[ids])
            if risk_pc and config.get('risk_aux',0)>0:loss=loss+config['risk_aux']*m.risk_loss(cc[ids],pp[ids],yp[ids])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        if ep%5==0 or ep==total:
            row=measure(ep)
            if stop is not None and row['stop_wmape']<best-1e-7:best=row['stop_wmape'];chosen=ep;last=ep
            if stop is not None and ep>=20 and ep-last>=20:break
    state.update(curve=curve,selected_epochs=chosen if stop is not None else total,parameters=sum(p.numel() for p in m.parameters()))
    return m,state


def load(path):
    z=torch.load(path,map_location='cpu',weights_only=True);s=z['state'];c=s['config']
    m=ConditionalMixerPC(s['n'],s['groups'],c.get('attention',False),risk_pc=bool(c.get('risk_pc',False)));m.load_state_dict(z['weights']);m.eval();return m,s


COMMON_RIDGE = 20.0
COMMON_CLIP = 0.03
COMMON_ALPHAS = (0.0, 0.25, 0.5, 1.0)


def _common_features(x,components,parent,groups,state=None):
    c,p=_validate_components(components,parent);x=np.asarray(x,float)
    if x.ndim!=2 or len(x)!=len(p) or not np.isfinite(x).all():raise ValueError('Bad common-error features')
    if state is None:
        xm=x.mean(0);xs=np.maximum(x.std(0),1e-6)
    else:
        xm=np.asarray(state['x_mean'],float);xs=np.asarray(state['x_scale'],float)
        if xm.shape!=(x.shape[1],) or xs.shape!=(x.shape[1],):raise ValueError('Bad common-error scaling state')
    xz=np.clip((x-xm)/xs,-8,8)
    q=np.column_stack([xz[:,g].mean(1) for g in groups])
    d=np.clip(np.log(c/p[:,None]),-RISK_LOG_CLIP,RISK_LOG_CLIP)
    spread=d.std(1)
    level=np.log(p)
    raw=np.column_stack([q,d,spread,level])
    if state is None:
        rm=raw.mean(0);rs=np.maximum(raw.std(0),1e-6)
        state={'x_mean':xm.tolist(),'x_scale':xs.tolist(),'raw_mean':rm.tolist(),'raw_scale':rs.tolist(),
               'groups':[list(map(int,g)) for g in groups],'ridge':COMMON_RIDGE,'clip':COMMON_CLIP,
               'family':'w07_common_error_specialist_g04'}
    else:
        rm=np.asarray(state['raw_mean'],float);rs=np.asarray(state['raw_scale'],float)
        if rm.shape!=(raw.shape[1],) or rs.shape!=(raw.shape[1],):raise ValueError('Bad common-error design state')
    return np.clip((raw-rm)/rs,-8,8),state


def fit_common_error(x,y,parent,components,groups):
    y=np.asarray(y,float);p=np.asarray(parent,float)
    if y.shape!=p.shape or (y<=0).any() or not np.isfinite(y).all():raise ValueError('Bad common-error target')
    a,state=_common_features(x,components,p,groups,None)
    target=np.clip(np.log(y/p),-0.08,0.08)
    z=np.column_stack([np.ones(len(a)),a])
    pen=np.eye(z.shape[1])*COMMON_RIDGE;pen[0,0]=0.0
    beta=np.linalg.solve(z.T@z+pen,z.T@target)
    state['beta']=beta.tolist();state['parameters']=int(len(beta))
    return state


def evaluate_common(state,x,parent,components,alpha=None):
    if alpha is None:alpha=float(state.get('alpha',1.0))
    if float(alpha) not in COMMON_ALPHAS:raise ValueError('Unsupported common-error alpha')
    p=np.asarray(parent,float);a,_=_common_features(x,components,p,state['groups'],state)
    beta=np.asarray(state['beta'],float);z=np.column_stack([np.ones(len(a)),a])
    if beta.shape!=(z.shape[1],):raise ValueError('Bad common-error beta')
    corr=np.clip(z@beta,-float(state.get('clip',COMMON_CLIP)),float(state.get('clip',COMMON_CLIP)))
    candidate=p*np.exp(corr);pred=p+float(alpha)*(candidate-p)
    if not np.isfinite(pred).all() or (pred<=0).any():raise ValueError('Invalid common-error prediction')
    return pred,{'log_correction':corr,'correction':corr,'candidate':candidate}


def _wmape(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    return float(np.abs(y-p).sum()/np.abs(y).sum())


def select_common_alpha(y,parent,candidate):
    y=np.asarray(y,float);p=np.asarray(parent,float);c=np.asarray(candidate,float)
    best_a=0.0;best=_wmape(y,p);parent_w=best
    rows=[]
    for a in COMMON_ALPHAS:
        q=p+float(a)*(c-p);w=_wmape(y,q);rows.append({'alpha':float(a),'wmape':w})
        if w<best-1e-12:best_a=float(a);best=w
    return best_a,{'parent_wmape':parent_w,'selected_wmape':best,'grid':rows}


def save_common(path,state):
    Path(path).write_text(json.dumps(state,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')


def load_common(path):
    state=json.loads(Path(path).read_text(encoding='utf-8'))
    if state.get('family')!='w07_common_error_specialist_g04' or 'beta' not in state:raise ValueError('Bad common-error checkpoint')
    return state


def fit_common(x,y,parent,components,groups,config=None,stop=None):
    """Compatibility wrapper for the pre-existing g04 contract test.
    The research arm uses fit_common_error + explicit inner-stop alpha selection;
    this wrapper expresses the same mechanism in one call.
    """
    cfg={} if config is None else dict(config)
    state=fit_common_error(x,y,parent,components,groups)
    if 'correction_cap' in cfg:state['clip']=float(cfg['correction_cap'])
    alpha=1.0;meta=None
    if stop is not None:
        sx,sy,sp,sc=stop
        candidate,_=evaluate_common(state,sx,sp,sc,alpha=1.0)
        alpha,meta=select_common_alpha(sy,sp,candidate)
    state['alpha']=float(alpha);state['alpha_selection']=meta
    return state


# g05 matched R09-style transfer: learn correction on paired B anchor, then
# add the frozen paired correction to the matched pc0 prediction with weight 1.
TRANSFER_MAX_EPOCHS=100
TRANSFER_MIN_EPOCHS=20
TRANSFER_PATIENCE=15
TRANSFER_MIN_DELTA=1e-6

class R09TransferResidual(nn.Module):
    def __init__(self,d,seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed)+1000003)
            self.net=nn.Sequential(nn.Linear(d,16,dtype=torch.double),nn.GELU(),
                nn.Linear(16,8,dtype=torch.double),nn.GELU(),nn.Linear(8,1,dtype=torch.double))
            nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):return self.net(x).squeeze(1)

def _transfer_predict(model,state,x,anchor):
    x=np.asarray(x,float);a=np.asarray(anchor,float)
    c=np.asarray(state['center'],float);q=np.asarray(state['scale'],float)
    z=torch.tensor(np.clip((x-c)/q,-8,8),dtype=torch.double)
    model.eval()
    with torch.no_grad():d=(float(state['gain'])*model(z)).clamp(-5,5).cpu().numpy()
    p=a*np.exp(d)
    return p,d

def fit_transfer(x,y,anchor,seed,stop=None,epochs=None):
    x=np.asarray(x,float);y=np.asarray(y,float);a=np.asarray(anchor,float)
    if x.ndim!=2 or y.shape!=(len(x),) or a.shape!=(len(x),) or (y<=0).any() or (a<=0).any():raise ValueError('Bad transfer arrays')
    torch.set_num_threads(1);center=x.mean(0);scale=np.maximum(x.std(0),1e-6);gain=.1*max(float(np.log(y).std()),1e-6)
    m=R09TransferResidual(x.shape[1],seed).double()
    st={'family':'g05_matched_r09_transfer','feature_count':x.shape[1],'seed':int(seed),'center':center.tolist(),'scale':scale.tolist(),'gain':gain,'width':16,'transfer_weight':1.0}
    z=torch.tensor(np.clip((x-center)/scale,-8,8),dtype=torch.double);ta=torch.tensor(a,dtype=torch.double);ty=torch.tensor(y,dtype=torch.double)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.003);mean=float(y.mean());best=float('inf');sel=0;stale=0;curve=[]
    if stop is not None:
        sx,sy,sa=map(lambda v:np.asarray(v,float),stop);p,_=_transfer_predict(m,st,sx,sa);best=float(np.abs(p-sy).mean()/mean);curve=[{'epoch':0,'paired_stop_normalized_mae':best}]
    limit=TRANSFER_MAX_EPOCHS if epochs is None else int(epochs);rng=np.random.default_rng(int(seed));done=0
    for ep in range(1,limit+1):
        done=ep;m.train();order=rng.permutation(len(x));tot=0.
        for j in range(0,len(order),256):
            ids=order[j:j+256];pred=ta[ids]*torch.exp((gain*m(z[ids])).clamp(-5,5));loss=torch.abs(pred-ty[ids]).mean()/mean
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();tot+=float(loss.detach())*len(ids)
        if stop is not None:
            p,_=_transfer_predict(m,st,sx,sa);score=float(np.abs(p-sy).mean()/mean);curve.append({'epoch':ep,'fit_normalized_mae':tot/len(x),'paired_stop_normalized_mae':score})
            if score<best-TRANSFER_MIN_DELTA:best=score;sel=ep;stale=0
            else:stale+=1
            if ep>=TRANSFER_MIN_EPOCHS and stale>=TRANSFER_PATIENCE:break
    st.update(selected_epochs=int(sel if stop is not None else limit),executed_epochs=int(done),curve=curve,parameters=int(sum(v.numel() for v in m.parameters())))
    return m,st

def evaluate_transfer(model,state,x,paired_anchor,current_parent):
    a=np.asarray(paired_anchor,float);p=np.asarray(current_parent,float)
    paired,d=_transfer_predict(model,state,x,a);corr=paired-a;out=p+corr
    if a.shape!=p.shape or not np.isfinite(out).all() or (out<=0).any():raise ValueError('Invalid transfer prediction')
    return out,{'paired_prediction':paired,'additive_correction':corr,'log_correction':d}

def save_transfer(path,model,state):torch.save({'weights':model.state_dict(),'state':state},path)
def load_transfer(path):
    z=torch.load(path,map_location='cpu',weights_only=False);st=z['state']
    if st.get('family')!='g05_matched_r09_transfer':raise ValueError('Bad transfer checkpoint')
    m=R09TransferResidual(int(st['feature_count']),int(st['seed'])).double();m.load_state_dict(z['weights']);m.eval();return m,st
