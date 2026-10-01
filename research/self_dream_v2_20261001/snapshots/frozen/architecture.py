"""Composable scratch models and FIT-only function libraries.

The conditional readout fits to official FIT labels, never a query target.
All preprocessing/anchor coefficients are freshly fitted in each partition.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import copy,time
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import SplineTransformer
torch.set_num_threads(1)

DOMAINS={'trunk':['mlp','product','attention'],'anchor':['linear','spline'],
 'interaction':['none','pair','triple'],'pc':[False,True],
 'context':['none','linear','library'],'target':['raw','log'],'function_bank':['shared','independent']}
DEFAULT=dict(trunk='mlp',anchor='spline',interaction='none',pc=False,context='none',target='log',function_bank='shared')
def critic(g):
    if set(g)!=set(DOMAINS):raise ValueError('Graph must contain only declared structural components')
    for k,v in g.items():
        if v not in DOMAINS[k]:raise ValueError('Invalid graph component '+k)
    if g['function_bank']=='independent' and g['context']!='library':raise ValueError('Independent functions require a library readout')
    return True
def wmape(y,p):return float(np.abs(np.asarray(y)-p).sum()/np.abs(y).sum())
def disjoint(a,b):
    if np.intersect1d(a,b).size:raise ValueError('Query labels overlap FIT bank')

class Net(nn.Module):
    def __init__(self,d,g):
        super().__init__();self.g=g;w=32
        self.main=nn.Sequential(nn.Linear(d+1,w),nn.GELU(),nn.Linear(w,w),nn.GELU())
        if g['trunk']=='attention':
            self.token=nn.Linear(1,16);self.field=nn.Parameter(torch.randn(d,16)*.02)
            self.attn=nn.TransformerEncoderLayer(16,2,32,dropout=0.,batch_first=True,norm_first=True,activation='gelu')
            self.pool=nn.Linear(16,w)
        if g['trunk']=='product':
            self.product=nn.Linear(d,w);self.gate=nn.Linear(d,w)
        if g['interaction']!='none':
            self.left=nn.Linear(d,8,bias=False);self.right=nn.Linear(d,8,bias=False)
            self.cross=nn.Linear(8,w,bias=False)
            if g['interaction']=='triple':self.third=nn.Linear(d,8,bias=False)
        self.head=nn.Linear(w,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        self.functions=nn.Linear(w,8)
        nn.init.normal_(self.functions.weight,std=.01);nn.init.zeros_(self.functions.bias)
        self.decoder=nn.Linear(w,d)
        if g['function_bank']=='independent':
            self.experts=nn.ModuleList([nn.Sequential(nn.Linear(d+1,24),nn.GELU(),nn.Linear(24,24),nn.GELU(),nn.Linear(24,1)) for _ in range(8)])
            masks=np.ones((8,d),dtype=np.float32)
            for i in range(6):masks[i,np.arange(d)%3==i%3]=0
            self.register_buffer('feature_masks',torch.tensor(masks))
            for e in self.experts:nn.init.zeros_(e[-1].bias);nn.init.normal_(e[-1].weight,std=.01)
    def forward(self,x,anchor):
        h=self.main(torch.cat([x,anchor[:,None]],1))
        if self.g['trunk']=='attention':
            tokens=self.token(x[...,None])+self.field[None]
            h=h+self.pool(self.attn(tokens).mean(1))
        if self.g['trunk']=='product':h=h+torch.tanh(self.product(x))*torch.sigmoid(self.gate(x))
        if self.g['interaction']!='none':
            cross=torch.tanh(self.left(x))*torch.tanh(self.right(x))
            if self.g['interaction']=='triple':cross=cross*torch.tanh(self.third(x))
            h=h+self.cross(cross)
        p=self.head(h).squeeze(-1);functions=self.functions(h)
        if self.g['function_bank']=='independent':
            functions=torch.cat([e(torch.cat([x*self.feature_masks[i],anchor[:,None]],1)) for i,e in enumerate(self.experts)],1)
            p=.5*p+.5*functions.mean(1)
        return p,functions,self.decoder(h),h

class Model:
    def __init__(self,g,x,y,ids,seed):
        critic(g);torch.manual_seed(seed);self.g=dict(g);self.seed=seed;self.ids=np.asarray(ids).copy()
        self.center=x.mean(0);self.scale=np.maximum(x.std(0),1e-6)
        self.x=np.clip((x-self.center)/self.scale,-6,6)
        z=np.log(y) if g['target']=='log' else np.asarray(y)
        self.ycenter=float(np.median(z));self.yscale=max(float(z.std()),1e-3)
        self.z=(z-self.ycenter)/self.yscale
        self.spline=SplineTransformer(n_knots=5,degree=3,include_bias=False) if g['anchor']=='spline' else None
        phi=self.spline.fit_transform(self.x) if self.spline is not None else self.x
        self.phicenter=phi.mean(0);self.phiscale=np.maximum(phi.std(0),1e-4)
        phi=np.c_[np.ones(len(x)),(phi-self.phicenter)/self.phiscale]
        penalty=np.eye(phi.shape[1]);penalty[0,0]=1e-6
        self.coeff=np.linalg.solve(phi.T@phi+penalty,phi.T@self.z)
        self.anchor=phi@self.coeff;self.residual=self.z-self.anchor
        self.net=Net(x.shape[1],g);self.tx=torch.tensor(self.x,dtype=torch.float32)
        self.ta=torch.tensor(self.anchor,dtype=torch.float32);self.ty=torch.tensor(self.residual,dtype=torch.float32)
        self.condition=None;self.refresh()
    def prep(self,x):
        a=np.clip((x-self.center)/self.scale,-6,6)
        phi=self.spline.transform(a) if self.spline is not None else a
        return a,np.c_[np.ones(len(a)),(phi-self.phicenter)/self.phiscale]@self.coeff
    def refresh(self):
        self.net.eval()
        with torch.no_grad():p,f,_,h=self.net(self.tx,self.ta)
        if self.g['context']=='none':self.condition=None;return
        raw=f.numpy() if self.g['context']=='library' else np.c_[self.x,h.numpy()[:,:8]]
        self.rc=raw.mean(0);self.rs=np.maximum(raw.std(0),.03)
        q=np.c_[np.ones(len(raw)),(raw-self.rc)/self.rs]
        self.ridge=np.eye(q.shape[1])*8.;self.ridge[0,0]=.01
        self.inverse=np.linalg.inv(q.T@q+self.ridge)
        self.condition=self.inverse@q.T@(self.residual-p.numpy());self.rfeatures=q
    def predict(self,x,ids=None,training=False):
        if ids is not None and not training:disjoint(self.ids,ids)
        if training and (ids is None or not np.array_equal(ids,self.ids)):raise ValueError('LOO diagnostic needs exact FIT bank')
        a,base=self.prep(x);self.net.eval()
        with torch.no_grad():p,f,_,h=self.net(torch.tensor(a,dtype=torch.float32),torch.tensor(base,dtype=torch.float32))
        out=p.numpy().astype(float)
        if self.condition is not None:
            raw=f.numpy() if self.g['context']=='library' else np.c_[a,h.numpy()[:,:8]]
            q=np.c_[np.ones(len(raw)),(raw-self.rc)/self.rs];correction=q@self.condition
            if training:
                leverage=np.einsum('ij,jk,ik->i',q,self.inverse,q)
                error=(self.residual-out-correction)/np.maximum(1-leverage,1e-5)
                correction=self.residual-out-error
            out=out+correction
        out=(out+base)*self.yscale+self.ycenter
        return np.exp(np.clip(out,-20,20)) if self.g['target']=='log' else np.maximum(out,1e-6)
    def save(self,p):
        # Local research checkpoint includes FIT-only preprocessing and bank, no external weights.
        import pickle
        with open(p,'wb') as f:pickle.dump(self,f)
    @staticmethod
    def load(p):
        import pickle
        with open(p,'rb') as f:return pickle.load(f)

def fit(g,x,y,ids,seed,selection=None,fixed_steps=None,max_steps=400,guard=None):
    m=Model(g,x,y,ids,seed);rng=torch.Generator().manual_seed(seed+11)
    opt=torch.optim.AdamW(m.net.parameters(),lr=.002,weight_decay=.001)
    best=float('inf');steps=0;state=copy.deepcopy(m.net.state_dict());curves=[];start=time.monotonic()
    def check(step):
        nonlocal best,steps,state
        m.refresh();row={'step':step,'fit_wmape':wmape(y,m.predict(x,ids,True))}
        if selection is not None:
            sx,sy,sids=selection;p=m.predict(sx,sids);row['search_wmape']=wmape(sy,p)
            if row['search_wmape']<best-1e-6:best=row['search_wmape'];steps=step;state=copy.deepcopy(m.net.state_dict())
        curves.append(row)
    check(0);limit=max_steps if fixed_steps is None else fixed_steps
    for step in range(1,limit+1):
        if guard:guard()
        m.net.train();ix=torch.randint(len(x),(64,),generator=rng)
        xx,aa,yy=m.tx[ix],m.ta[ix],m.ty[ix];p,fs,_,_=m.net(xx,aa)
        loss=torch.abs(p-yy).mean()
        if g['context']=='library':
            mask=(torch.rand((len(ix),8),generator=rng)>.35).float()
            loss=loss+.5*(torch.abs(fs-yy[:,None])*mask).sum()/mask.sum().clamp_min(1)
        if g['pc']:
            mask=torch.rand(xx.shape,generator=rng)<.2;masked=xx.masked_fill(mask,0)
            _,_,recon,_=m.net(masked,aa)
            loss=loss+.05*((recon-xx).square()*mask).sum()/mask.sum().clamp_min(1)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2);opt.step()
        if step%50==0 or step==limit:check(step)
    if selection is not None:m.net.load_state_dict(state)
    else:steps=limit
    m.refresh()
    return m,{'steps':int(steps),'curves':curves,'seconds':time.monotonic()-start,'parameters':sum(p.numel() for p in m.net.parameters())}
